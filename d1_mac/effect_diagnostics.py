"""Audit the learned comparisons on new Settle prefixes, separately from closed-loop tests."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np
from .effect_probe import fit,sample
from .grip_effect import model,signatures,prepare,predict
from .effect_cases import ROOT,save
from .settle_diagnostics import paired

SEED=713216
ARMS=('hold','soften','release')


def accuracy(rows,leave_out=False):
    def estimate(c):
        if leave_out:
            # Never fit on earlier/later probes of the evaluated trajectory.
            weights=prepare(fit([r for r in rows if r['name']!=c['name']]))
        else:weights=model()[1]
        return predict(c['obs'],weights)
    p=np.array([estimate(r) for r in rows])
    scores=np.array([[r['arms'][k]['score'] for k in ARMS] for r in rows])
    success=np.array([[r['arms'][k]['passed'] for k in ARMS] for r in rows])
    margin=scores[:,0:1]-scores[:,1:]
    predictions=np.column_stack([np.zeros(len(p)),p]).argmin(1)
    out=dict(n=len(rows),selected=np.bincount(predictions,minlength=3).tolist())
    for k,j in [('hold',np.zeros(len(rows),int)),('predicted',predictions),('oracle',scores.argmax(1))]:
        idx=np.arange(len(rows)),j
        out[k]=dict(passed=int(success[idx].sum()),score=float(scores[idx].mean()))
    for j,k in enumerate(ARMS[1:]):
        mask=abs(margin[:,j])>1.e-8
        truth=margin[mask,j]>0
        out[k]=dict(non_tied=int(mask.sum()),hold_better=int(truth.sum()),
                    correct=int((truth==(p[mask,j]>0)).sum()))
    return out


def main(a):
    d=json.loads((ROOT/'blind.json').read_text())
    if d['weights']!=signatures():raise ValueError('Unmatched policy')
    rows=d['rows']
    training=json.loads((ROOT/'probes.json').read_text())['rows']
    rng=np.random.default_rng(SEED)
    jobs=[]
    for group in ('fresh','moving'):
        # One probe per trial. Sample only where Settle actually intervened.
        eligible=[r for r in rows if r['group']==group and r['before']['active']>=10]
        for i in rng.choice(len(eligible),48,replace=False):
            r=eligible[i]
            jobs.append((dict(r,prior=r['previous']),int(rng.integers(1,r['before']['active']))))
    with ProcessPoolExecutor(a.workers) as pool:probes=list(pool.map(sample,jobs))
    same=[r for r in rows if r['previous']['passed'] and r['current']['passed']]
    edge=paired([[r[k]['upward_Ns'] for k in ('previous','current')] for r in same])
    info=dict(weights=d['weights'],seed=SEED,development=accuracy(training,True),
              independent=accuracy(probes),edge=edge,rows=probes)
    save(ROOT/'diagnostics.json',info)
    print(info['independent'],edge)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    main(p.parse_args())
