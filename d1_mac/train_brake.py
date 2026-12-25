"""Search dynamic transfer actions on Adaptive, then select with the full Wide stack."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .grip_adaptive import Adaptive
from .grip_brake import Braking, LIMIT
from .grip_train import run, samples

SEED = 316475


def cases(seed, n):
    rng = np.random.default_rng(seed)
    for d in samples(rng, n):
        speed = rng.uniform(.62, .80)
        yield d, speed, rng.uniform(.45,.59), rng.uniform(1.65,2.5)/speed, rng.uniform(.55,1.5)


def evaluate(task):
    case, weights, final = task
    d, start, end, t0, duration = case
    base = Adaptive
    if final:
        from .grip_wide import Wide
        base = Wide

    class Candidate(Braking, base):
        brake_action = weights

    def ramp(t):
        return start + (end-start)*min(1., max(0., (t-t0)/duration))

    r = run((d, start, True, False), controller=lambda _: Candidate(), schedule=ramp, audit=True)
    if not r['passed']:
        return [False, -35.+2*r['wheel_edge_crossings'], 0, 0., 0., 0.]
    score = (15 + 3*r['active_steps'] - .034*r['upward_Ns']
             - 12*r['speed_rmse_mps'] - .17*r['peak_pitch_deg'])
    return [True, score, r['active_steps'], r['upward_Ns'], r['speed_rmse_mps'], r['peak_pitch_deg']]


def assess(pool, batch, domains, final=False):
    out = iter(pool.map(evaluate, ((c,w,final) for w in batch for c in domains)))
    results = []
    for w in batch:
        a = np.asarray([next(out) for _ in domains])
        valid = a[a[:,0]>0]
        stats = valid.mean(0)[2:].tolist() if len(valid) else None
        results.append(dict(weights=w.tolist(), n=len(a), passed=len(valid), score=float(a[:,1].mean()),
                            means_active_Ns_rmse_pitch=stats))
    return sorted(results, key=lambda r:r['score'], reverse=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--select', type=Path, help='Path to warm-start search JSON')
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.select:
            history = json.loads(args.select.read_text())
            candidates = [np.zeros_like(LIMIT)] + [np.asarray(h[0]['weights']) for h in history['epochs']]
            final = assess(pool, candidates, list(cases(SEED+100, 44)), final=True)
            baseline = next(c for c in final if not any(c['weights']))
            chosen = max(final, key=lambda r:(r['passed'],r['score']))
            print('Final',baseline,chosen,flush=True)
            history.update(selection=final, selected=chosen)
        else:
            rng = np.random.default_rng(SEED)
            mean, std = np.zeros_like(LIMIT), LIMIT*.46
            history = dict(seed=SEED, epochs=[])
            for epoch in range(9):
                domains = list(cases(SEED+epoch+1, 7))
                batch = np.clip(rng.normal(mean,std,(14,len(mean))),-LIMIT,LIMIT)
                batch[0] = mean
                rows = assess(pool, batch, domains)
                elite = np.asarray([r['weights'] for r in rows[:4]])
                mean = .27*mean + .73*elite.mean(0)
                std = np.maximum(.1*LIMIT, .44*std+.56*elite.std(0))
                history['epochs'].append(rows)
                print(epoch, rows[0]['passed'], round(rows[0]['score'],3), mean.round(3), flush=True)
                args.output.write_text(json.dumps(history))
    args.output.write_text(json.dumps(history, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
