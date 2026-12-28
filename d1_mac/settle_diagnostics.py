"""Distinguish changed exit timing from the effect of the post-exit control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from .grip_settle import Settle,signatures
from .settle_cases import ROOT,WINDOW,measure
from .select_phase import save


def first_exit(c):
    """Re-run both policies from rest. Keep the first release, before any divergence."""
    def run(disable):
        loads=[]
        release=[]
        class Recorder(Settle):
            def step(self,body,speed,edges,delta,axle,force):
                was=self.in_recovery
                u=super().step(body,speed,edges,delta,axle,force)
                if self.checked and was and not self.in_recovery:release.append(len(loads))
                loads.append((float(sum(force[:2])),float(sum(force[2:]))))
                return u
        m,_=measure(c,Recorder,disable=disable)
        if disable is None and m!=c['current']:raise ValueError(c['name'])
        if release[0]!=c['after']['release_ticks'][0]:raise ValueError('First exit changed')
        return loads[:release[0]+WINDOW+1]
    a,b=run('landing'),run(None)
    k=c['after']['release_ticks'][0]
    if a[:k+1]!=b[:k+1]:raise ValueError('Unmatched state before action')
    return dict(name=c['name'],tick=k,without=a[k:],full=b[k:])


def paired(values):
    v=np.asarray(values,float)
    diff=v[:,1]-v[:,0]
    rng=np.random.default_rng(916707)
    ids=rng.integers(0,len(v),size=(5000,len(v)))
    return dict(n=len(v),means=v.mean(0).tolist(),delta=float(diff.mean()),
                ci95=np.quantile(diff[ids].mean(1),[.025,.975]).tolist())


def diagnostics(rows,recordings):
    both=[r for r in rows if r['previous']['passed'] and r['current']['passed']]
    post=[r for r in both if r['before']['transitions'] and r['after']['transitions']]
    score=dict(edge=paired([[r[k]['upward_Ns'] for k in ('previous','current')] for r in both]),
               jump=paired([[r[k]['total_jump']/r[k]['transitions'] for k in ('before','after')]
                            for r in post]))
    # Compare t+1...t+8 on the same clock, even if a new recovery is requested.
    # For the share change use exactly the same supported transitions on both sides.
    delta,unloaded=[],[]
    for rec in recordings:
        ns=min(len(rec[k]) for k in ('without','full'))
        if ns!=WINDOW+1:continue
        loads=np.array([rec[k] for k in ('without','full')])
        total=loads.sum(2)
        good=(total>=56).all(0)
        valid=good[1:] & good[:-1]
        unloaded.append((total[:,1:]<56).mean(1))
        if valid.any():
            share=loads[:,:,0]/np.maximum(1.,total)
            delta.append(abs(np.diff(share,axis=1))[:,valid].mean(1))
    score.update(first_exit=paired(delta),first_unloaded=paired(unloaded))
    return score


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    d=json.loads((ROOT/'blind.json').read_text())
    assert d['weights']==signatures()
    targets=[r for r in d['rows'] if r['after']['release_ticks']]
    with ProcessPoolExecutor(a.workers) as pool:trials=list(pool.map(first_exit,targets))
    metrics=diagnostics(d['rows'],trials)
    save(ROOT/'diagnostics.json',dict(weights=d['weights'],metrics=metrics,rows=trials,
                                      seed=916707,bootstrap=5000))
    print(metrics)
