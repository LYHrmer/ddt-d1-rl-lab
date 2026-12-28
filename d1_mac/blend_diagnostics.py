"""Preselected held-out checks of force-value ordering under the old continuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from .blend_samples import (ROOT, cases, collect, start, difference, save, prior_signatures)
from .grip_blend import FORCE, signatures, model, estimate, features
from .train_blend import targets


def routes():
    return [c for c in cases('blind') if c['index']%4==0]


def middle(c,n):
    return [n//2] if n else []


def probe(c):
    return collect(c,start_session=start,schedule=middle,extra=difference)


def report(trials):
    heads=model()['heads']
    rows=[]
    for c,t in zip(routes(),trials,strict=True):
        if c!=t['case']:
            raise ValueError('Wrong force probe')
        for r in t['rows']:
            x=features(r['obs'])
            pred=np.stack([estimate(heads[k],x) for k in FORCE])
            rows.append(dict(name=c['name'],tick=r['tick'],previous=r['previous'],
                            target=targets(r).tolist(),predicted=pred.tolist()))
    stats={}
    left,right=np.triu_indices(8,k=1)
    for i,k in enumerate(FORCE):
        y=np.array([r['target'][i] for r in rows])
        p=np.array([r['predicted'][i] for r in rows])
        dy=y[:,left]-y[:,right]
        dp=p[:,left]-p[:,right]
        mask=abs(dy)>=.2
        # Count decision points as well as pairs. Pairs within one probe
        # share a common prefix and must never be treated as independent.
        stats[k]=dict(n=len(rows),points=int(mask.any(1).sum()),pairs=int(mask.sum()),
                      correct=int((mask&(dy*dp>0.)).sum()),mae=float(abs(y-p).mean()),
                      zero_mae=float(abs(y).mean()),
                      predicted_best=float(y[np.arange(len(y)),p.argmax(1)].mean()),
                      prior=float(y[np.arange(len(y)),[r['previous'] for r in rows]].mean()))
    return dict(weights=signatures(),records=rows,summary=stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stage',choices=['collect','report'])
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    path=args.work/'probes.json'
    if args.stage=='collect':
        sig=prior_signatures()
        rows=[]
        with ProcessPoolExecutor(args.workers) as pool:
            for r in pool.map(probe,routes()):
                rows.append(r)
                if len(rows)%8==0:
                    print(len(rows),flush=True)
        if sig!=prior_signatures():
            raise ValueError('Reference weights changed')
        save(path,dict(weights=sig,trials=rows))
    else:
        d=json.loads(path.read_text())
        if d['weights']!=prior_signatures():
            raise ValueError('Stale force probes')
        out=report(d['trials'])
        save(ROOT/'diagnostics.json',out)
        print(out['summary'])
