"""Select joint residuals by finite-horizon return, with one decision per slowdown."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .grip_coord import CONTEXT, Coordinated, option
from .grip_coord_action import ROOT, VERSION, LIMIT
from .grip_train import DT, SPEC
from .grip_load_train import road
from .train_coord import SEED, archive, prefix, ramp, random_cases, watch


def score_one(job):
    c,bank=job
    orig=prefix(c,Coordinated)
    scores=[]
    for w in bank:
        s,a,start=deepcopy(orig)
        s.grip.candidate=w
        watch(s,a)
        p=s.p
        surface=road(c['domain'])
        positions=s.prefix_positions
        err=peak=0.
        entry=None
        for i in range(start,SPEC['ticks']):
            v=ramp(c,(i-c['domain']['delay'])*DT)
            s.command(dict(speed=v),i*DT)
            if surface:surface(p)
            s.step(i*DT)
            if entry is None and s.grip.entry is not None:
                entry=s.grip.entry
            x=float(p.d.qpos[0])
            positions.append(x)
            err+=(v-p.d.qvel[0])**2
            peak=max(peak,abs(p.pitch()*57.29578))
            if s.terminal and s.terminal!='finish':break
            if x < -2.4 or abs(p.d.qpos[1])>s.width/2-.32:break
            if x>=SPEC['goal'] or s.terminal:break
            if i>=125 and x-positions[-126]<.04:break
        steps=[min(t.peak_command_air)>=20 and None not in t.cross_ms for t in a.stairs]
        j=sum(map(sum,a.upward.values()))
        j_act=sum(sum(a.upward[t]) for b,t in zip(steps,a.stairs) if b)
        wheels=p.d.geom_xpos[p.w]
        good=(x>=SPEC['goal'] and s.terminal in (None,'finish',False,'') and all(None not in t.cross_ms for t in a.stairs)
              and (wheels[:,0]-p.m.geom_size[p.w,0]).min()>=a.stairs[-1].x and wheels[:,2].min()>a.stairs[-1].top)
        score=3*sum(steps)-.033*j-.015*j_act-.16*peak-12*np.sqrt(err/(i-start+1))
        scores.append([int(good),round(float(score),5),sum(steps),round(float(j),3)])
        if len(scores)==1: features=entry
        if features!=entry:raise ValueError('Candidate leaked into the context')
    return dict(index=c['index'],group=c['group'],x=features,values=scores)


def fit(rows):
    """Learn a small contextual policy without episode indices or world state.

    A split must have support from both sides. Strong penalty on a loss
    where another proposed action passes. Score all options on identical starts.
    """
    all_x=np.asarray([r['x'] for r in rows])
    z=np.asarray([r['values'] for r in rows])
    rewards=np.where(z[:,:,0]>0,z[:,:,1],-85.)
    # Replay the historical distribution more often than synthetic ramps.
    rewards*=np.asarray([3. if r['group']=='brake' else 1. for r in rows])[:,None]
    score=rewards.sum(0)
    def branch(ids,depth):
        utility=rewards[ids].sum(0)
        j=int(np.argmax(utility+.012*score))
        best=float(utility[j]),dict(action=j,n=len(ids))
        if depth==0 or len(ids)<12:return best
        for k in range(len(CONTEXT)):
            values=all_x[ids,k]
            for t in np.unique(np.quantile(values,[.25,.4,.5,.6,.75])):
                lo=ids[values<=t]
                hi=ids[values>t]
                if min(len(lo),len(hi))<6:continue
                left,a=branch(lo,depth-1)
                right,b=branch(hi,depth-1)
                total=left+right-14.
                if total>best[0]:
                    best=total,dict(feature=k,split=float(t),left=a,right=b)
        return best
    return branch(np.arange(len(rows)),2)[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--keep',type=int,default=8)
    args=p.parse_args()
    epochs=json.loads((args.work/'epochs.json').read_text())
    screened=json.loads((args.work/'screen.json').read_text())
    ids=[r['k'] for r in screened[:args.keep]]
    bank=[np.zeros_like(LIMIT).tolist()]+[r['weights'] for r in screened[:args.keep]]
    cases=archive()+list(random_cases(SEED+2,24))+list(random_cases(SEED+3,48))+list(random_cases(SEED+4,32,True))
    for i,c in enumerate(cases[48:]):
        c['index']=i
    rows=[]
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(score_one,((c,bank) for c in cases)):
            rows.append(row)
            if len(rows)%8==0:
                print(len(rows),np.array([r['values'] for r in rows])[:,:,0].sum(0),flush=True)
                (args.work/'partial.json').write_text(json.dumps(rows))
    tree=fit([r for r in rows if r['x'] is not None])
    for g in ('brake','fresh','moving'):
        scores=[r['values'][option(tree,r['x']) if r['x'] is not None else 0] for r in rows if r['group']==g]
        print(g,len(scores),np.sum(scores,axis=0),flush=True)
    print(tree,flush=True)
    report=dict(seed=SEED,epochs=epochs,screen=screened,bank=ids,development=rows)
    policy=dict(context=CONTEXT,version=VERSION,weights=bank,tree=tree)
    for name,d in [('training',report),('policy',policy)]:
        (args.out/(name+'.json')).write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
