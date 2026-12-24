"""Black-box reinforcement learning of the depth-conditioned gait coordinator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .drive_server import Session
from .fusion_audit import _Trace
from .fusion_policy import INITIAL,LOW,HIGH,KEYS,save
from .fusion_world import GOAL
from .mixed_eval import write_csv
from .step_env import DT

SEED=290843
# Mirror perturbations in parameter space. All candidates see the same layouts.
SIGMA=np.array([.19,.037,.073,.036,.24,.16,.019,.175,.039,.07,.062,.048,.004,.19,.23,14.,.68,.004,.004])


def trial(task):
    layout,weights=task
    s=Session('fusion',layout=layout,fusion_weights=weights)
    p=s.p
    radii=[[],[]]
    trace=None
    near=[100.,100.]
    prior=-2.
    peak=peak_roll=0.
    heading=.5
    cruise=[]
    for i in range(1670):
        now=i*DT
        s.command(dict(speed=2.2),now)
        s.step(now)
        x,y=p.d.qpos[:2]
        rot=p.d.xmat[p.b]
        peak_roll=max(peak_roll,abs(math.atan2(rot[7],rot[8])))
        for j,box in enumerate(s.world.boxes):
            if abs(x-box['x'])<=.25:
                radii[j].append(float(p.d.qvel[0]))
            if abs(x-box['x'])<=.54:
                near[j]=min(near[j],abs(y-box['y'])-box['hy']-.32)
        if 2.<=x<=3.:
            cruise.append(float(p.d.qvel[0]))
        if x<3.:
            peak=max(peak,p.d.qvel[0])
        # Ground truth is used only for the observer, never to pick an action.
        if trace is None and x>=s.world.edges[0][0]-1.1:
            trace=_Trace(s,False)
            s.sensors.record=trace.record
        if s.world.edges[0][0]-.60<x<s.world.edges[0][0]-.50:
            heading=abs(math.atan2(rot[3],rot[0]))
        if s.terminal:
            break
        if i%125==0:
            if i>0 and x-prior<.03:
                break
            prior=x
    active=crossed=0
    if trace:
        for step in trace.stairs:
            if None not in step.cross_ms:
                crossed+=1
                active+=int(min(step.peak_command_air)>=20.)
    success=int(s.terminal=='finish' and x>=GOAL and crossed==4)
    times=(i+1)*DT
    gap=min(near)
    v1,v2=(float(np.mean(a)) if a else 0. for a in radii)
    line=float(np.mean(cruise)) if cruise else 0.
    # Favour reliable active climbing first. Penalise near misses before
    # rewarding speed so a fast collision or a timeout cannot win.
    score=(12*x+140*success+22*active+7*crossed+24*(active==4)+
           34*(v1+v2)+30*min(line,2.2)+12*min(peak,2.2)-
           6.8*times-125*heading-45*peak_roll-390*max(0.,.076-gap)
           -70*abs(y)-220*s.sensors.collision-85*(s.terminal=='fallen'))
    return dict(layout=layout,terminal=s.terminal or 'timeout',elapsed=times,x=float(x),y=float(y),
                active=active,crossed=crossed,success=success,full=int(success and active==4),
                approach=line,first=v1,second=v2,yaw_deg=math.degrees(heading),margin_proxy=float(gap),
                reward=float(score))


def batch(pool,weights,design,log,iteration):
    tasks=[(layout,w) for layout in design for w in weights]
    values=np.empty((len(design),len(weights)))
    full=np.zeros(len(weights),int)
    passed=full.copy()
    collision=full.copy()
    for k,r in enumerate(pool.map(trial,tasks)):
        j,i=divmod(k,len(weights))
        log.append(dict(iteration=iteration,member=i,**r))
        values[j,i]=r['reward']
        full[i]+=r['full']
        passed[i]+=r['success']
        collision[i]+=r['terminal']=='collision'
    score=values.mean(0)+.22*np.sort(values,axis=0)[:max(1,len(design)//4)].mean(0)
    return score,full,passed,collision


def train(out,jobs,rounds):
    t=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(SEED)
    centre=np.array(INITIAL)
    sigma=SIGMA.copy()
    options=[centre.copy()]
    log=[]
    generations=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(rounds):
            eps=rng.normal(size=(5,len(centre)))
            proposals=np.clip(centre+sigma*np.vstack((eps,-eps)),LOW,HIGH)
            weights=np.vstack((centre,INITIAL,proposals))
            generations.append(weights)
            # Include both mirror orientations, jittering each pair independently.
            layouts=[int(2*rng.integers(15500,98500)+j%2) for j in range(4)]
            scores,full,passed,hits=batch(pool,weights,layouts,log,i)
            best=np.argsort(-scores)[:4]
            elites=weights[best]
            centre=.2*centre+.8*elites.mean(0)
            sigma=np.maximum(SIGMA*.19,.5*sigma+.5*elites.std(0))
            if (i+1)%3==0 or i==rounds-1:
                options.extend([centre.copy(),elites[0].copy()])
            print(i+1,'success',passed[best[0]],'active',full[best[0]],'score',scores[best[0]].round(2),
                  'pass_speed',round(centre[7],2),'tread',round(centre[11],2),flush=True)
            np.savez(out/'search.npz',weights=generations,candidates=options)
            write_csv(out/'training.csv',log)
        elapsed=perf_counter()-t
        dev=[]
        validation=[0,*range(27021,27033)]
        metrics=batch(pool,options,validation,dev,rounds)
        scores,full,passed,hits=metrics
        write_csv(out/'validation.csv',dev)
    table=[]
    for i,w in enumerate(options):
        default=dev[i]['full']
        table.append(dict(candidate=i,passed=int(passed[i]),active=int(full[i]),collisions=int(hits[i]),
                          default=default,score=float(scores[i])))
        print(table[-1],flush=True)
    winner=max(table,key=lambda r:(-r['collisions'],r['default'],r['passed'],r['active'],r['score']))
    save(out/'policy.json',options[winner['candidate']])
    record=dict(seed=SEED,jobs=jobs,rounds=rounds,train=len(log),validation=len(dev),parameters=KEYS,
                candidates=table,selected=winner['candidate'],train_s=elapsed,elapsed_s=perf_counter()-t)
    (out/'fit.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print('winner',winner,round(record['elapsed_s'],1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=7)
    p.add_argument('--rounds',type=int,default=9)
    args=p.parse_args()
    train(args.out,args.jobs,args.rounds)
