"""Held-out risk ranking and paired confidence intervals. No policy updates."""
import argparse
import json
from pathlib import Path
import numpy as np
from .phase_prediction import prepare,risk_model
from .phase_cases import ROOT
from .test_axle import name
from .select_phase import save


def risk_scores(x,y):
    def one(z,label):
        pos=z[label]
        neg=np.sort(z[~label])
        correct=np.searchsorted(neg,pos,side='left')+np.searchsorted(neg,pos,side='right')
        return dict(frames=len(label),positives=len(pos),auc=float(correct.mean()/(2*len(neg))))
    weight=risk_model()
    logits=np.einsum('ij,kj->ik',x,weight[:,1:])+weight[:,0]
    return {k:one(logits[:,j],y[:,j].astype(bool)) for j,k in enumerate(('drive','tilt'))}


def compare(rows,base):
    def vector(r,k):
        v=r[k]
        return [float(v['passed']),float(v['passed'] and v['active_steps']==4),v['speed_rmse_mps']]
    rng=np.random.default_rng(916707)
    diffs=np.array([vector(r,'current') for r in rows])-np.array([vector(r,base) for r in rows])
    both=np.array([r['current']['passed'] and r[base]['passed'] for r in rows])
    def interval(d):
        ids=rng.integers(0,len(d),size=(5000,len(d)))
        return dict(delta=float(np.mean(d)),ci95=np.quantile(d[ids].mean(1),[.025,.975]).tolist())
    summary={k:interval(diffs[:,j]) for j,k in enumerate(('pass','active4','rmse'))}
    summary['matched_rmse']=interval(diffs[both,2])
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    a=p.parse_args()
    data=json.loads((ROOT/'blind.json').read_text())
    rows=data['rows']
    traces=[prepare(np.load(a.work/(name(c)+'.npy'))) for c in rows]
    x,y=[np.concatenate(t) for t in zip(*traces)]
    scores=risk_scores(x,y)
    info=dict(weights=data['weights'],risk=scores,bootstrap=5000,seed=916707)
    for key in ('all','fresh','moving'):
        group=[r for r in rows if key=='all' or r['group']==key]
        info[key]={b:compare(group,b) for b in ('previous','wheel','default')}
    save(ROOT/'diagnostics.json',info)
    print(scores,info['all']['previous'])
