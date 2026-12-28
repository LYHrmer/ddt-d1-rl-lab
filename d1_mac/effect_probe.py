"""Same-prefix interventions for learning the value of continued recovery."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import math
import numpy as np
from .grip_settle import Settle
from .effect_cases import ROOT,HARD,GUARDS,archive,save

OBS=('progress_debt','debt_rate','righting','pitch_rate','load_shift','load_travel',
     'grip','slip','authority','risk','tracking','tilt','time','share','pitch')
SEED=271380


class History(Settle):
    def clear_settle(self):
        super().clear_settle()
        self.recent=deque(maxlen=12)
        self.effect_lag=self.effect_value=self.effect_gain=0.
        self.effect_obs=None

    def duration_score(self,score,x,angle,gyro,error):
        score=super().duration_score(score,x,angle,gyro,error)
        self.recent.append((error,abs(angle),self.share,self.settle_ready,x[15]))
        h=self.recent
        n=len(h)
        k=min(4,n)
        self.effect_lag=.02*sum(v[0] for v in h)
        recent=sum(h[n-i-1][0] for i in range(k))/k
        travel=sum(abs(h[i][2]-h[i-1][2]) for i in range(1,n))
        self.effect_obs=(self.effect_lag,recent-self.effect_lag/(n*.02),h[0][1]-abs(angle),
                         gyro,self.share-h[0][2],travel,sum(v[3] for v in h)/n,
                         sum(v[4] for v in h)/n,self.capacity,self.instability,error,
                         abs(angle),math.tanh(self.settle_age/35.),self.share,angle)
        return score


class Probe(History):
    """Branch at the nth active tick. Release or weaken only for this probe."""
    def __init__(self,at,arm):
        self.at=at
        self.arm=arm
        self.fork=None
        self.trace=sha256()
        self.tick=0
        super().__init__()

    def step(self,body,speed,edges,delta,axle,force):
        if not self.fork:
            self.trace.update(np.asarray([*body,speed,*axle,*force],dtype='<f8').tobytes())
        self.tick+=1
        return super().step(body,speed,edges,delta,axle,force)

    def duration_score(self,score,*args):
        score=super().duration_score(score,*args)
        if self.fork is None and score>0 and self.active_ticks==self.at:
            self.fork=(self.tick,self.trace.hexdigest(),self.effect_obs)
        if self.fork and self.arm=='release' and self.tick-self.fork[0]<6:
            return -1.
        return score

    def shape_response(self,on,u,*args):
        soften=on and self.arm=='soften' and self.fork and self.tick-self.fork[0]<12
        if soften:base=self.phase_filter.copy()
        super().shape_response(on,u,*args)
        if soften:self.phase_filter[:]=base+.1*(self.phase_filter-base)


def utility(m):
    # Only award low support costs for a complete traversal.
    ok=m['passed']
    return (5*m['end_x_m']-85*m['speed_rmse_mps']-.35*m['peak_pitch_deg']
            +ok*(100+5*m['active_steps']+12*(m['active_steps']==4)-.14*m['upward_Ns']))


def sample(job):
    from .train_feedback import measure
    c,at=job
    fork=None
    values={}
    for arm in ('hold','soften','release'):
        m,a=measure(c,Probe,at=at,arm=arm)
        if arm=='hold':
            assert m==c['prior'] and a.fork
            fork=a.fork
        if fork!=a.fork:raise ValueError('Unmatched pre-action observations')
        values[arm]=dict(score=utility(m),passed=m['passed'],active=m['active_steps'],
                         rmse=m['speed_rmse_mps'],edge=m['upward_Ns'])
    return dict(name=c['name'],at=at,tick=fork[0],prefix=fork[1],obs=list(map(float,fork[2])),arms=values)


def fit(rows):
    x=np.array([r['obs'] for r in rows])
    center=x.mean(0)
    scale=x.std(0).clip(.001)
    z=np.clip((x-center)/scale,-3,3)
    a=np.column_stack([np.ones(len(z)),z])
    scores=np.asarray([[r['arms'][k]['score'] for k in ('hold','soften','release')] for r in rows])
    y=np.tanh((scores[:,0:1]-scores[:,1:])/28.)
    reg=np.eye(a.shape[1])*18.
    reg[0,0]=.1
    gram=np.einsum('ij,ik->jk',a,a)
    coef=np.linalg.solve(gram+reg,np.einsum('ij,ik->jk',a,y))
    return dict(features=list(OBS),center=center.tolist(),scale=scale.tolist(),coef=coef.T.tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    src=archive()
    rng=np.random.default_rng(SEED)
    ordinary=[k for k,c in src.items() if k not in HARD+GUARDS and c['events']['active']>=10]
    jobs=[]
    for k in HARD+GUARDS+rng.choice(ordinary,88,replace=False).tolist():
        n=src[k]['events']['active']
        at=[4,n//3,2*n//3] if k in HARD else [int(rng.integers(1,n))]
        jobs.extend((src[k],j) for j in at)
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[]
        for r in pool.map(sample,jobs):
            rows.append(r)
            if len(rows)%20==0:print(len(rows),flush=True)
    save(ROOT/'probes.json',dict(seed=SEED,model=fit(rows),rows=rows))
