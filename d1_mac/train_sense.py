"""On-policy episodic policy search with common random numbers and an unseen selector."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time
import numpy as np
from .axle_cases import measure
from .sense_cases import save,cases
from .grip_sense import Sense,VERSION,KEYS,SCALE,ROOT,dependencies


class Proposal(Sense):
    """Explore the box-constrained action family before the deployment projection."""
    def eligible(self,i):
        return True


def rollout(job,actor=Proposal):
    c,z=job
    r=measure(c,actor,params=z)[0]
    success=int(r['passed'])
    full=int(success and r['active_steps']==4)
    # Terminal return, pre-failure progress and secondary economy/stability.
    reward=(18.*success+2.8*full+.46*r['active_steps']+min(3.2,r['end_x_m'])
            -.035*r['peak_pitch_deg']-1.6*r['speed_rmse_mps']
            -.005*r['upward_Ns']-.00012*r['batteryJ'])
    return reward,success,full,int(r['state']=='fallen'),r['speed_rmse_mps'],r['upward_Ns']


def test(pool,candidates,rows):
    trials=[(c,z) for c in rows for z in candidates]
    d=np.array(list(pool.map(rollout,trials))).reshape(len(rows),len(candidates),-1)
    return d


def record(z,d):
    score,success,full,falls,error,support=d.T
    return dict(params=list(z),n=len(d),passed=int(success.sum()),active4=int(full.sum()),
                falls=int(falls.sum()),avg=float(score.mean()),rmse=float(error.mean()),
                support=float(support.mean()))


def train(work,workers,gens,n):
    start=time.monotonic()
    rng=np.random.default_rng(805812)
    ref=dependencies()
    hard,near,random,dev=[list(cases(k)) for k in ('hard','near','train','validation')]
    history=[]
    mu=np.zeros(len(KEYS))
    sigma=np.ones(len(KEYS))
    keep=[mu.copy()]
    with ProcessPoolExecutor(workers) as pool:
        for i in range(gens):
            noise=rng.normal(size=(n//2,len(KEYS)))
            sample=np.clip(mu+sigma*np.concatenate([noise,-noise]),-3.,3.)
            candidates=np.vstack([keep[0],mu,sample])
            batch=hard[:2]+[a[j] for a,k in ((hard[2:],6),(near,4),(random,6))
                            for j in rng.choice(len(a),k,replace=False)]
            d=test(pool,candidates,batch)
            order=np.argsort(-d[:,:,0].mean(0))
            elite=candidates[order[:4]]
            mu=.26*mu+.74*elite.mean(0)
            sigma=np.maximum(.24,.50*sigma+.50*elite.std(0))
            keep.append(candidates[order[0]].copy())
            stats=[record(z,x) for z,x in zip(candidates,d.transpose(1,0,2))]
            history.append(dict(cases=[c['name'] for c in batch],stats=stats))
            save(work/'search.json',history)
            print(i,'zero',stats[0]['passed'],'top',stats[order[0]],flush=True)
        keep.append(mu)
        choices=np.unique(np.asarray(keep),axis=0)
        # Select on separate domains and revisit the complete failure bank.
        d=test(pool,choices,dev+hard+near)
    board=[]
    for z,v in zip(choices,d.transpose(1,0,2)):
        n0,n1=len(dev),len(dev)+len(hard)
        val,old,local=record(z,v[:n0]),record(z,v[n0:n1]),record(z,v[n1:])
        score=.60*val['avg']+.25*old['avg']+.15*local['avg']
        board.append(dict(score=score,dev=val,hard=old,near=local))
        print(round(score,4),val,old['passed'],local['passed'],flush=True)
    if ref!=dependencies():
        raise ValueError('Policy input changed')
    save(ROOT/'training.json',dict(seed=805812,scale=SCALE,history=history,selection=board,
         generations=gens,workers=workers,seconds=time.monotonic()-start,
         policy_rollouts=sum(len(g['cases'])*len(g['stats']) for g in history),
         evaluation_rollouts=len(choices)*len(d)))
    from .select_sense import select
    select(work,workers)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--gens',type=int,default=5)
    p.add_argument('--n',type=int,default=12)
    a=p.parse_args()
    train(a.work,a.workers,a.gens,a.n)
