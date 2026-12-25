"""Fit a conservative one-decision recovery policy using archived paired outcomes."""
from pathlib import Path
import argparse
import json
import numpy as np
from .reserve_cases import ROOT,archive
from .reserve_context import enabled, FEATURES

def value(c):
    old,new=c['previous'],c['current']
    if old['passed']!=new['passed']:
        return 55. if new['passed'] else -94.
    if not old['passed']:return 0.
    def benefit(r):
        a=r['active_steps']
        return (4*a+6*(a==4)-80*r['speed_rmse_mps']-.024*r['upward_Ns']
                -35*r['load_jump']-.003*r['wheel_cap_ms']-.17*r['peak_pitch_deg'])
    return benefit(new)-benefit(old)

def fit(rows,x,depth):
    ids=np.array([i for i,r in enumerate(x) if r is not None])
    X=np.asarray([x[i] if x[i] is not None else np.zeros(len(FEATURES)) for i in range(len(x))])
    reward=np.asarray([value(c) for c in rows])
    # Candidate cuts depend on training observations, never on a route label.
    cuts=[]
    for k in range(X.shape[1]):
        for t in np.unique(np.quantile(X[ids,k],np.arange(1,11)/11.)):
            cuts.append((k,float(t)))
    mask=np.asarray([X[:,k]<=t for k,t in cuts])
    def leaf(total,n):
        return (max(0.,total),dict(enable=bool(total>0.),n=int(n)))
    def solve(i,d):
        gain=reward[i]
        total=float(gain.sum())
        n=len(i)
        best=leaf(total,n)
        if d==0 or n<30:return best
        m=mask[:,i]
        a=m.sum(1)
        left=np.einsum('ij,j->i',m,gain)
        utility=np.where((a>=15)&(a<=n-15),np.maximum(left,0)+np.maximum(total-left,0)-24.,-1.)
        if d==1:
            candidates=[int(np.argmax(utility))]
        else:
            candidates=np.flatnonzero(utility>=0)
        for j in candidates:
            if utility[j]<0:continue
            if d==1:
                if utility[j]<=best[0]:continue
                l,u=leaf(left[j],a[j])
                r,v=leaf(total-left[j],n-a[j])
            else:
                l,u=solve(i[m[j]],d-1)
                r,v=solve(i[~m[j]],d-1)
            if l+r-24.>best[0]:
                k,t=cuts[j]
                best=(float(l+r-24.),dict(feature=k,split=t,left=u,right=v))
        return best
    return solve(ids,depth)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args()
    rows=json.loads((args.work/'first/archive.json').read_text())['rows']
    features=json.loads((args.work/'features.json').read_text())
    for r,c,x in zip(rows,archive(),features,strict=True):
        if any(r[k]!=v for k,v in c.items() if k!='previous'):raise ValueError('Archive changed')
        if x is None and r['previous']!=r['current']:raise ValueError('No trigger but changed outcome')
    options=[]
    for d in (1,2,3):
        score,t=fit(rows,features,d)
        keep=[x is not None and enabled(t,x) for x in features]
        chosen=[r['current'] if hit else r['previous'] for r,hit in zip(rows,keep)]
        passed=sum(r['passed'] for r in chosen)
        full=sum(r['active_steps']==4 for r in chosen if r['passed'])
        levels=sum(r['active_steps'] for r in chosen if r['passed'])
        print(d,round(score,1),sum(keep),keep[46],passed,levels,full,t,flush=True)
        options.append(dict(depth=d,tree=t,score=score,keep46=keep[46],passed=passed,active=levels,full=full))
    best=max((r for r in options if r['keep46']),key=lambda r:r['score'])
    args.out.mkdir(parents=True,exist_ok=True)
    policy=json.loads((args.work/'first/policy.json').read_text())
    policy.update(features=FEATURES,tree=best['tree'])
    trials=[dict(x=x,value=round(value(r),6),passed=r['current']['passed'],
                 active=r['current']['active_steps']) for x,r in zip(features,rows)]
    for name,r in [('guard',dict(candidates=options,trials=trials)),('policy',policy)]:
        (args.out/(name+'.json')).write_text(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
