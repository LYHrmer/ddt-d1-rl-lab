"""Learn a two-clause policy over causal contact and support features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .grip_joint import ROOT, Joint, context, enabled
from .grip_joint_train import archive, road, run


def fit(x,z,m=8):
    # Each candidate literal excludes at least one development regression.
    # Combine two literals, discard any conjunction admitting a regression.
    ops=[]
    for j in range(x.shape[1]):
        order=np.argsort(x[:,j])
        for n in range(m,len(order)-m+1):
            a,b=order[n-1:n+1]
            if z[a]!=-1 and z[b]!=-1:continue
            split=float((x[a,j]+x[b,j])/2.)
            if x[a,j]<x[b,j]:ops.append((j,split,bool(z[b]==-1)))
    masks=np.array([(x[:,j]<=t)==f for j,t,f in ops])
    q=masks[:,z==-1].astype(int)
    indices=np.argwhere(np.triu((q@q.T)==0))
    masks=masks[indices[:,0]]&masks[indices[:,1]]
    # Keep a high-coverage representative for each corrected-case subset.
    # Two conjunctions must jointly cover *all* corrected cases.
    coverage=masks[:,z>0].astype(int)
    key=coverage@2**np.arange(coverage.shape[1])
    order=np.argsort(-masks.sum(1))
    _,single=np.unique(key[order],return_index=True)
    selected=order[single]
    masks=masks[selected]
    conditions=[[ops[j] for j in indices[i]] for i in selected]
    miss=1-masks[:,z>0].astype(np.int16)
    can=np.argwhere(np.triu((miss@miss.T)==0))
    if not len(can):
        raise ValueError('No feasible two-clause policy')
    counts=np.logical_or(masks[can[:,0]],masks[can[:,1]]).sum(1)
    a,b=can[counts.argmax()]
    return int(counts.max()),[conditions[a],conditions[b]]


def collect(job):
    i,case,weights=job

    class Candidate(Joint):
        entry_features=None

        def step(self,*args):
            before=self.use_joint
            out=super().step(*args)
            if before is None and self.use_joint is not None:
                self.entry_features=context([*self.last,*self.support,self.uncertainty])
            return out

    agent=Candidate(weights)
    d=case['domain']
    result=run((d,case['command'],True,False),controller=lambda _:agent,
               road=road(d),audit=True,stage_detail=True)
    result['handoffs']=agent.handoffs
    return dict(row=i,features=agent.entry_features,candidate=result)


def publish(out,cases,rows):
    ids=[r['row'] for r in rows]
    if ids!=[i for i,c in enumerate(cases) if c['command']<.60]:
        raise ValueError('Only the 272 historical low-speed trials may enter selection')
    x=np.asarray([r['features'] for r in rows])
    z=np.array([int(r['candidate']['passed'])-int(cases[i]['current']['passed'])
                for i,r in zip(ids,rows)])
    accepted,rules=fit(x,z)
    active=np.asarray([enabled(rules,features) for features in x])
    if active.sum()!=accepted or active[z<0].any() or not active[z>0].all():
        raise ValueError('Unresolved training regression')
    (out/'candidate.json').write_text(json.dumps(rows,separators=(',',':'),allow_nan=False)+'\n')
    (out/'selector.json').write_text(json.dumps(dict(rules=rules,accepted=accepted),indent=2)+'\n')
    print(len(ids),int((z>0).sum()),int((z<0).sum()),accepted)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    weights=np.asarray(json.loads((args.out/'policy.json').read_text())['control'])
    cases=archive()
    jobs=[(i,c,weights) for i,c in enumerate(cases) if c['command']<.60]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(collect,jobs))
    publish(args.out,cases,rows)


if __name__=='__main__':
    main()
