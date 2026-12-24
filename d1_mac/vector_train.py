"""Derivative-free policy search on short, command-conditioned MuJoCo episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from .drive_server import SteeringSensors,world_for
from .step_env import Plant,ZERO,START,DT
from .vector_policy import VectorPolicy,VERSION,NAMES,INITIAL
from .mixed_eval import write_csv

SEED=276117
#                 freq,hip,phase,knee,dz, ratio, kx,ky,bias,cross,lean, yaw P,D,sweep,drive,bias,ki,kix
SIGMA=np.array([.21,.010,.23,.034,.16,.08,.32,.31,.013,.015,.044,1.3,.22,.017,1.3,.83,.52,.52])
LOW=np.array([2.35,.023,.05,.060,.40,.25,-.25,-.16,-.06,-.022,-.12,.85,-.2,.005,1.,-2.5,0.,0.])
HIGH=np.array([3.95,.091,1.42,.245,1.25,.80,1.6,1.4,.06,.065,.12,10,1.25,.08,7.,2.5,2.2,2.4])


@lru_cache(maxsize=1)
def scene():
    return world_for('flat').model


def trial(task):
    w,cmd=task
    vx,vy,omega,ticks,idle=cmd
    p=Plant(scene(),fast_flat=True)
    s=SteeringSensors()
    g=VectorPolicy(w)
    for i in range(START+idle):
        p.advance(0.,ZERO,s)
    points=[]
    init=p.d.qpos[:2].copy()
    for i in range(ticks+45):
        rot=p.d.xmat[p.b].reshape(3,3)
        angle=math.atan2(rot[1,0],rot[0,0])
        lateral=float(s.velocity@rot[:2,1])/max(.25,math.hypot(*rot[:2,1]))
        action=(vx,vy,omega) if i<ticks else (0.,0.,0.)
        base,steer,legs=g.step(*action,s.forward_speed(rot),lateral,angle,p.d.qvel[5])
        term=p.advance(base,ZERO,s,steer=steer,leg_offsets=legs)
        rot=p.d.xmat[p.b].reshape(3,3)
        points.append((*p.d.qpos[:2]-init,math.atan2(rot[1,0],rot[0,0]),math.acos(min(1.,rot[2,2]))))
        if term:
            return dict(reward=-800.,x=None,y=None,yaw=None,peak=None,tip=None,stop=None)
    a=np.array(points)
    # Reward only. All policy observations are IMU/gyro projections.
    tim=np.arange(1,len(a)+1)*DT
    phase=np.minimum(tim,ticks*DT)*omega
    c,b=np.cos(phase),np.sin(phase)
    x=(vx*b-vy*(1.-c))/omega if omega else vx*np.minimum(tim,ticks*DT)
    y=(vy*b+vx*(1.-c))/omega if omega else vy*np.minimum(tim,ticks*DT)
    target=np.column_stack([x,y,phase])
    err=a[:,:3]-target
    err[:,2]=np.arctan2(np.sin(err[:,2]),np.cos(err[:,2]))
    dx,dy,dz=abs(err[-1])
    peak=np.max(abs(err[:,2]))
    tip=np.max(a[:,3])
    stop=np.linalg.norm(a[-1,:2]-a[-10,:2])
    # Smoothed tracking error rejects false success via an end-of-run lunge.
    velocity=np.mean(abs((err[20:ticks]-err[:ticks-20])/.4),axis=0)
    loss=((880 if not vx else 145)*dx+265*dy+427*dz+245*peak+70*tip+
          np.mean(abs(err),axis=0)@[110,80,150]+velocity@[70,75,55]+420*stop)
    return dict(reward=float(-loss),x=float(dx),y=float(dy),yaw=float(dz),peak=float(peak),
                tip=float(tip),stop=float(stop))


def design(rng,i):
    duration=lambda:int(rng.integers(86,167))
    sign=1 if i%2 else -1
    v=float(rng.uniform(.4,.79))
    u=float(rng.uniform(.123,.228))
    turn=float(rng.uniform(.18,.58))
    return [(0.,.18*sign,0.,150,0),(0.,-u*sign,0.,duration(),int(rng.integers(0,27))),
            (.60,.18*sign,0.,150,0),(v,-u*sign,0.,duration(),4),
            (v,.16*sign,sign*turn,105,0),
            (.50,0.,-sign*turn,112,0) if i%2 else (0.,.18*sign,0.,125,35)]


def evaluate(pool,weights,specs,rows,step):
    vals=np.zeros((len(weights),len(specs)))
    tasks=[(tuple(map(float,w)),s) for w in weights for s in specs]
    for k,r in enumerate(pool.map(trial,tasks)):
        i,j=divmod(k,len(specs))
        rows.append(dict(update=step,member=i,spec=j,command=specs[j],**r))
        vals[i,j]=r['reward']
    return vals.mean(1)+.18*np.sort(vals,axis=1)[:,:2].mean(1)


def train(out,jobs,rounds):
    start=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(SEED)
    centre=np.array(INITIAL)
    sigma=SIGMA.copy()
    rows=[]
    options=[centre.copy()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(rounds):
            noise=rng.standard_normal((9,len(centre)))
            weights=np.clip(centre+np.concatenate((noise,-noise))*sigma,LOW,HIGH)
            weights=np.vstack((centre,weights,INITIAL))
            scores=evaluate(pool,weights,design(rng,step),rows,step)
            elite=weights[np.argsort(-scores)[:5]]
            centre=.22*centre+.78*elite.mean(0)
            sigma=np.maximum(SIGMA*.12,sigma*.58+.42*elite.std(0))
            print(step+1,'score',np.round([scores[-1],scores[0],scores.max()],1),flush=True)
            if (step+1)%3==0 or step+1==rounds:
                options.extend((centre.copy(),elite[0].copy()))
                np.savez(out/'options.npz',weights=options)
        write_csv(out/'training.csv',rows)
        dev=[]
        specs=[s for i in range(4) for s in design(rng,100+i)]
        scores=evaluate(pool,options,specs,dev,rounds)
        write_csv(out/'selection.csv',dev)
    idx=int(scores.argmax())
    chosen=options[idx]
    model=dict(version=VERSION,parameters=dict(zip(NAMES,chosen)))
    (out/'policy.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    info=dict(seed=SEED,jobs=jobs,rounds=rounds,episodes=len(rows),dev=len(dev),selected=idx,
              scores=scores.tolist(),elapsed_s=perf_counter()-start)
    (out/'train.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(info,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--rounds',type=int,default=18)
    args=p.parse_args()
    train(args.out,args.jobs,args.rounds)
