"""Compare conditional and averaged wheel choices from identical held-out snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .conditional_samples import cases
from .conditional_eval import references, trial, summary
from .grip_conditional import model, signatures
from .train_conditional import ROOT, policy, rank_drive, targets, read, save, describe


def neighbours(work,workers):
    def cv_group(t):
        return t['case']['parent']=='CV64'
    near = read(work,'near')
    if [t['case'] for t in near]!=list(cases('near')):
        raise ValueError('Unexpected neighbourhood')
    cv = [t for t in near if cv_group(t)]
    with ProcessPoolExecutor(workers) as pool:
        old = list(pool.map(references,[t['case'] for t in cv]))
        rows = list(pool.map(trial,old))
    save(ROOT/'neighbours.json',dict(weights=signatures(),summary=summary(rows,False)['all'],
                                     probes=describe(cv),rows=rows))


def decision(row):
    d = model()
    w = d['weights']
    x = row['obs']
    p,k,_,q = policy(x,w,d['forest'])
    opposite = rank_drive(q,1-p,x,w)[0]
    marginal = rank_drive(q,p,x,w,'marginal')[0]
    _,_,mixed,flip,utility = targets(row['arms'])
    best = float(utility[p].max())
    def score(a):
        return dict(mode=a,regret=float(best-utility[p,a]),
                    failed=row['arms'][4*p+a]['failed'])
    return dict(tick=row['tick'],pose=p,opposite=opposite,conditional=score(k),
                marginal=score(marginal),mixed=mixed,flip=flip)


def stats(rows):
    data = dict(n=len(rows),switches=sum(r['conditional']['mode']!=r['opposite'] for r in rows),
                different=sum(r['conditional']['mode']!=r['marginal']['mode'] for r in rows))
    for k in ('conditional','marginal'):
        data[k] = dict(failed=sum(r[k]['failed'] for r in rows),
                       regret=float(np.mean([r[k]['regret'] for r in rows])) if rows else None,
                       best=sum(r[k]['regret']<=1.e-8 for r in rows))
    return data


def diagnose(work):
    held = read(work,'blind')
    if [t['case'] for t in held]!=list(cases('blind')):
        raise ValueError('Unexpected independent inputs')
    rows = [dict(name=t['case']['name'],**decision(r)) for t in held for r in t['rows']]
    groups = dict(all=stats(rows), reversal=stats([r for r in rows if r['flip']]),
                  terminal=stats([r for r in rows if r['mixed']]))
    print(groups)
    save(ROOT/'diagnostics.json',dict(weights=signatures(),stats=describe(held),groups=groups,rows=rows))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--near',action='store_true')
    args = p.parse_args()
    if args.near:
        neighbours(args.work,args.workers)
    else:
        diagnose(args.work)
