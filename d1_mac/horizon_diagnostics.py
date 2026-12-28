"""Independent checks of action ranking, without reselecting a controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .grip_horizon import ROOT, WINDOWS, Horizon, model, signatures, estimate, features
from .horizon_eval import validate, comparison
from .horizon_samples import cases
from .train_feedback import measure
from .train_horizon import labels, returns, changes, read, describe, save, FOCUS


def inspect(c,r,d):
    x = features(r['obs'])
    score = np.array([estimate(d['heads'][k],x) for k in WINDOWS])
    v = returns(r)
    split,lift,flip = changes(r)
    return dict(name=c['name'],tick=r['tick'],prior=r['previous'],split=split,lift=lift,flip=flip,
                returns=v.tolist(),targets=labels(r).tolist(),estimates=score.tolist(),
                status=[a[-1]['state'] for a in r['arms']],active=[a[-1]['active'] for a in r['arms']])


def summary(rows):
    # Do not treat the 28 pairs at one decision as 28 independent trials.
    a,b = np.triu_indices(8,k=1)
    v = np.array([r['returns'] for r in rows])
    scores = np.array([r['estimates'] for r in rows])
    y = np.array([r['targets'] for r in rows])
    result = {}
    for j,k in enumerate(WINDOWS):
        vr = v[:,j]
        diff = vr[:,a]-vr[:,b]
        mask = abs(diff)>=.10
        def rank(z):
            gap = (z[:,a]-z[:,b])
            best = z.argmax(axis=1)
            observed = vr[np.arange(len(rows)),best]
            return dict(correct=int(((diff*gap>0)&mask).sum()),
                        chosen_regret=float((vr.max(axis=1)-observed).mean()),
                        chosen_passed=sum(int(r['status'][n]=='finish') for r,n in zip(rows,best)))
        result[k] = dict(pairs=int(mask.sum()),points=int(mask.any(axis=1).sum()),
                         mean_abs_error=float(abs(scores[:,j]-y[:,j]).mean()),
                         own=rank(scores[:,j]),short=rank(scores[:,0]))
    return result


class OriginalDrive(Horizon):
    """Let the horizon policy choose posture but force original wheel allocation."""
    def select(self,obs):
        pose,_ = super().select(obs)
        self.recent_bias = 0.
        return pose,0


def hold(c):
    return measure(c,OriginalDrive)[0]


def control(workers):
    d = json.loads((ROOT/'blind.json').read_text())
    validate(d['rows'],'blind')
    with ProcessPoolExecutor(workers) as pool:
        rows = [dict(name=r['name'],current=r['current'],hold=v)
                for r,v in zip(d['rows'],pool.map(hold,cases('blind')),strict=True)]
    if d['weights']!=signatures():
        raise ValueError('Changed model')
    report = comparison(rows,('current','hold'))
    print(report)
    save(ROOT/'control.json',dict(weights=signatures(),common=report,rows=rows))


def main(work):
    d = model()
    data = read(work,'probe')
    rows = [inspect(t['case'],r,d) for t in data for r in t['rows']]
    details = summary(rows)
    print(describe(data),details)
    focus = [t for t in read(work,'history') if t['case']['name'] in FOCUS]
    save(ROOT/'diagnostics.json',dict(weights=signatures(),samples=describe(data),metrics=details,
                                      rows=rows,development=focus))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--hold',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.hold:
        control(args.workers)
    else:
        main(args.work)
