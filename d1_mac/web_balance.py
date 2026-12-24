"""Train and evaluate the 8 cm Web residual using the published WASM model.

Run from the repository root with Node 22.18+ and a built static site:
  python -m d1_mac.web_balance layouts --folder .mac-cache/web-balance
  python -m d1_mac.web_balance train --site .mac-cache/site
  python -m d1_mac.web_balance evaluate --site .mac-cache/site

Training writes a candidate to the output folder. Evaluation uses the weights
embedded in the given build. For a new candidate rebuild the site with its
web-policy.json first. No evaluation rollout uses the training checkpoints.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import queue
from statistics import mean
import subprocess

import numpy as np

from .web_recovery import PRIOR, STRESS, dump, summary

HERE = Path(__file__).parent
RESULTS = HERE/'results/summit'
FRESH = tuple(range(32101, 32117))
LONG = ('fusion_trail', 'fusion_ridge')
TRAIN = PRIOR+STRESS
VERSION = 'D1-summit-web-v1'
KEYS = ('hip', 'gap', 'f', 'r', 'start', 'rg', 'fg', 'rear', 'tip', 'knee', 'bias', 'boost',
        'end', 'trail', 'exit')


def make_layouts(file):
    from .fusion_world import course
    from .balance_world import course as long_course
    rows = json.loads((HERE/'results/recovery/web-input.json').read_text())
    for seed in FRESH:
        w = course(seed, rise=.08)
        rows[f'{seed}-8'] = dict(seed=seed, profile=w.profile, boxes=w.boxes)
    for seed in (0, *FRESH[:4]):
        for name in LONG:
            key = name if seed==0 else f'{name}-{seed}'
            w = long_course(name, seed)
            rows[key] = dict(seed=seed, goal=w.goal, width=w.width, segments=w.segments,
                             profile=w.profile, boxes=w.boxes)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False)+'\n')


@contextmanager
def workers(site, source, jobs):
    available = queue.Queue()
    with ExitStack() as stack:
        for _ in range(jobs):
            proc = stack.enter_context(subprocess.Popen(
                ['node', str(HERE/'test_drive_balance.mjs'), str(site), str(source)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
            stack.callback(proc.stdin.close)
            available.put(proc)

        def query(ids, parameters=None):
            worker = available.get()
            try:
                payload = dict(ids=ids, parameters=parameters)
                worker.stdin.write(json.dumps(payload, allow_nan=False)+'\n')
                worker.stdin.flush()
                line = worker.stdout.readline()
                if not line:
                    raise RuntimeError(f'WASM worker exited ({worker.poll()})')
                return json.loads(line)
            finally:
                available.put(worker)

        yield query


def rank(rows):
    # Prioritize complete landings and active motion before trading off pitch
    # and speed. The air reward saturates so an extra-long flight cannot win.
    supported = sum(r['ok'] and r['loaded']==4 for r in rows)
    active = sum(r['ok'] and r['active']==4 for r in rows)
    miss = sum(4-r['active'] for r in rows if r['ok'])
    cost = sum(2.8*r['rms']+.5*r['pitch']+1.8*max(-.4, min(.4, -r['min']))
               -.012*sum(min(40, a) for a in r['air']) for r in rows)/len(rows)
    return supported, active, -miss, -cost


def fit(query, pool):
    rng = np.random.default_rng(3716)
    center = np.array([.016, 1., 0., 0., 0., .002, 0., .001, 0., 0., 0., 0., -2., 2., -.18])
    scale = np.array([.005, 1.9, 1.5, 1.35, 1.2, .013, .012, .004, .0024, .003, .08, .085, 2.5, 4., .20])
    limit = np.array([.038, 10., 9., 8., 8., .09, .09, .032, .02, .025, .5, .6, 16., 18., .95])
    hard = [28704, 28709, 28701, 28703, 28707, 28835, 28845, 28840]
    others = [i for i in TRAIN if i not in hard]
    trials = []

    def score(seeds, options, generation):
        ids = [f'{seed}-8' for seed in seeds]
        for candidate, rows in zip(options, pool.map(lambda w: query(ids, w), options), strict=True):
            trials.append(dict(generation=generation, seeds=seeds, parameters=candidate, rank=rank(rows)))

    for generation in range(4):
        batch = hard+rng.choice(others, size=3, replace=False).tolist()
        pop = [center]+[center+scale*rng.normal(size=len(center)) for _ in range(15)]
        if generation==0:
            pop[:4] = [np.zeros(len(center)), np.array([.016]+[0.]*(len(center)-1)),
                       center, np.array([.016, 3.]+[0.]*(len(center)-2))]
        options = [dict(zip(KEYS, np.round(np.clip(v, -limit, limit), 6).tolist(), strict=True))
                   for v in pop]
        score(batch, options, generation)
        elite = sorted(trials[-16:], key=lambda r: r['rank'], reverse=True)[:5]
        top = np.array([[r['parameters'][k] for k in KEYS] for r in elite])
        center = .26*center+.74*top.mean(axis=0)
        scale = .40*scale+.59*top.std(axis=0)
    best = sorted(trials, key=lambda r: r['rank'], reverse=True)[:12]
    score(TRAIN, [r['parameters'] for r in best], 'select')
    return trials


def save_fit(trials, folder):
    best = max((r for r in trials if r['generation']=='select'), key=lambda r: r['rank'])
    policy = dict(version=VERSION, parameters=best['parameters'])
    dump(folder/'web-policy.json', policy)
    dump(folder/'web-fit.json', dict(version=VERSION, rng_seed=3716, selected=best, trials=trials))
    return policy


def metrics(rows):
    stats = summary(rows)
    passed = [r for r in rows if r['passed']]
    stats.update(adjusted=sum(r['adjusted'] for r in rows),
                 last_loaded=sum(r['terminalSupport'] for r in passed),
                 active_by_step=[sum(r['airMs'][i]>=20 for r in passed) for i in range(4)])
    if passed:
        stats.update(mean_pitch_rms_deg=mean(r['rms'] for r in passed),
                     mean_peak_pitch_deg=mean(r['pitch'] for r in passed),
                     mean_last_rear_air_ms=mean(r['lastAirMs'][1] for r in passed),
                     mean_last_upward_ns=mean(r['lastUpwardNs'] for r in passed))
    return stats


def report(rows, site, source, folder):
    config = json.loads((site/'controller.json').read_text())
    index = {row['id']: row for row in rows}
    layouts = json.loads(source.read_text())
    assert index.keys()==layouts.keys() and len(index)==len(rows)
    cases = {}

    def collect(name, ids):
        group = [index[key] for key in ids]
        common = [r for r in group if r['before']['passed'] and r['after']['passed']]
        stats = {k: metrics([r[k] for r in group]) for k in ('before', 'after')}
        paired = {k: metrics([r[k] for r in common]) for k in ('before', 'after')} if common else {}
        cases[name] = dict(summary=stats, paired_passes=paired, episodes=group)

    for name, seeds in [('prior', PRIOR), ('stress', STRESS)]:
        for h in (5, 6, 7, 8):
            collect(f'{name}_{h*10}', [f'{i}-{h}' for i in seeds])
    collect('independent_80', [f'{i}-8' for i in FRESH])
    for route in LONG:
        collect(route, [route, *(f'{route}-{i}' for i in FRESH[:4])])
    demos = {}
    for route, key in [('fusion', '0-5'), ('fusion_70', '28831-7'), ('fusion_80', '28704-8'),
                       *[(name, name) for name in LONG]]:
        spec = next(c for c in config['courses'] if c['id']==route)
        assert all(spec[k]==layouts[key][k] for k in ('profile', 'boxes'))
        demos[route] = index[key]
        assert demos[route]['after']['passed'] and demos[route]['after']['active']==4, route
    for key, pair in index.items():
        if key.endswith(('-5', '-6', '-7')):
            assert pair['before']==pair['after'], key
    record = dict(policy=config['summit'], baseline=config['recovery'],
                  input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  requested_mps=2.2, timeout_s=45, long_timeout_s=90,
                  pitch_window_m=[-.50, .60], demos=demos,
                  default_height_sweep=[index[f'0-{i}'] for i in (5, 6, 7, 8)], cases=cases)
    dump(folder/'web.json', record)
    return {name: value['summary'] for name, value in cases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['layouts', 'train', 'evaluate'])
    parser.add_argument('--site', type=Path, default=Path('.mac-cache/site'))
    parser.add_argument('--source', type=Path, default=RESULTS/'web-input.json')
    parser.add_argument('--folder', type=Path, default=Path('.mac-cache/web-balance'))
    parser.add_argument('--jobs', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.mode=='layouts':
        make_layouts(args.folder/'web-input.json')
        return
    with workers(args.site, args.source, args.jobs) as query, ThreadPoolExecutor(args.jobs) as pool:
        if args.mode=='train':
            print(save_fit(fit(query, pool), args.folder))
        else:
            ids = json.loads(args.source.read_text())
            pairs = list(pool.map(lambda key: query([key])[0], ids))
            print(report(pairs, args.site, args.source, args.folder))


if __name__=='__main__':
    main()
