"""Select a braking response at first risk using paired episodic returns."""
import argparse
import json
from pathlib import Path
import numpy as np
from .axle_cases import ROOT
from .grip_axle import FEATURES, VERSION, choose
from .test_axle import name, report, save, write


def benefit(a,b):
    """Use common finishes for shaping. A shorter failed run cannot earn a bonus."""
    if a['passed']!=b['passed']:return 76. if b['passed'] else -130.
    if not a['passed']:return 0.
    def reward(r):
        n=r['active_steps']
        return (4*n+5*(n==4)-96*r['speed_rmse_mps']-36*r['p95_mps']-4*r['peak_error_mps']
                -.20*r['peak_pitch_deg']-.025*r['upward_Ns']-24*r['load_jump']
                -.060*r['front_cap_ms']-.012*r['front_near_ms']
                -.042*r['rear_cap_ms']-.009*r['rear_near_ms'])
    return reward(b)-reward(a)


def fit(entries,returns,depth,min_leaf=15,penalty=21.,features=FEATURES):
    ids=np.flatnonzero([e is not None for e in entries])
    x=np.asarray([e if e is not None else np.zeros(len(features)) for e in entries])
    y=np.asarray(returns)
    cuts=[(k,float(t)) for k in range(len(features))
          for t in np.unique(np.quantile(x[ids,k],np.arange(1,11)/11.))]
    masks=np.asarray([x[:,k]<=t for k,t in cuts])

    def leaf(scores,n):
        best=int(np.argmax(scores))
        return float(scores[best]),dict(mode=best,n=int(n))

    def solve(i,d):
        n=len(i)
        gain=y[i]
        total=gain.sum(0)
        best=leaf(total,n)
        if d==0 or n<2*min_leaf:return best
        m=masks[:,i]
        count=m.sum(1)
        left=np.column_stack([np.einsum('ij,j->i',m,gain[:,j]) for j in range(gain.shape[1])])
        right=total-left
        valid=(count>=min_leaf)&(count<=n-min_leaf)
        utility=np.where(valid,left.max(1)+right.max(1)-penalty,-np.inf)
        if d==1:
            j=int(np.argmax(utility))
            if utility[j]<=best[0]+1e-8:return best
            candidates=[j]
        else:
            candidates=np.flatnonzero(valid)
        for j in candidates:
            if d==1:
                a,l=leaf(left[j],count[j])
                b,r=leaf(right[j],n-count[j])
            else:
                a,l=solve(i[m[j]],d-1)
                b,r=solve(i[~m[j]],d-1)
            if a+b-penalty>best[0]+1e-8:
                feature,cut=cuts[j]
                best=(a+b-penalty,dict(feature=feature,cut=cut,left=l,right=r))
        return best
    return solve(ids,depth)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    work=p.parse_args().work
    cases=json.loads((work/'archive-previous.json').read_text())
    actions=json.loads((work/'screen.json').read_text())
    options=[json.loads((work/f'finalist{i}.json').read_text()) for i in (0,1)]
    epochs=[r['epoch'] for r in options]
    arms=[actions[i]['action'] for i in epochs]
    trials=[]
    entries=[]
    rewards=[]
    for c,a,b in zip(cases,*[r['rows'] for r in options],strict=True):
        assert a['entry']==b['entry']
        entries.append(a['entry'])
        runs=[c['previous'],a['metrics'],b['metrics']]
        if a['entry'] is None:assert runs[0]==runs[1]==runs[2]
        trials.append(runs)
        rewards.append([benefit(runs[0],r) for r in runs])

    def rollout(tree):
        rows=[]
        for c,x,s in zip(cases,entries,trials,strict=True):
            k=choose(tree,x) if x is not None else 0
            rows.append(dict(c,current=s[k],mode=k))
        return rows

    models=[]
    for depth in (1,2,3):
        score,tree=fit(entries,rewards,depth)
        rows=rollout(tree)
        g=report(rows)
        s=g['current']
        print(depth,round(score,2),s['passed'],len(g['fixed']),len(g['lost']),
              s['front_cap_ms'],s['speed_rmse_mps'],flush=True)
        models.append(dict(depth=depth,tree=tree,score=score,metrics=g))
    best=max(models,key=lambda r:r['score'])
    rows=rollout(best['tree'])
    records=[dict(case=name(c),entry=x,returns=r,mode=c['mode'])
             for c,x,r in zip(rows,entries,rewards,strict=True)]
    write('guard.json',dict(records=records,models=models,
          constant=[report(rollout(dict(mode=i))) for i in (1,2)]))
    write('policy.json',dict(version=VERSION,features=FEATURES,action=arms,epochs=epochs,tree=best['tree']))
    # test_axle archive reruns the deployed controller and asserts equality for every field.
    save('archive',rows)

if __name__=='__main__':main()
