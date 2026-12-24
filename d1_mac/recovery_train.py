"""Paired, risk-sensitive policy search on physical mixed-course approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy,deepcopy
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .drive_server import Session
from .fusion_world import course,GOAL
from .fusion_audit import _Trace
from .mixed_eval import write_csv
from .recovery_policy import N,LIMIT,save,Recovery

SEED=450713
# These are replay-buffer indices, never inputs of a controller.
HARD=(28707,28708,28709,28711,28715,28835,28837,28839,28841,28842)
ZERO=np.zeros((2,N))
START=np.array([215.,5.,5.,.005])
ALIGN_STD=np.array([90.,2.2,1.35,.0035])
SIGMA=np.array([.006,.009,.010,.012,.06,.07,.034,.025,.62,.74,.85,.005])


def fork(s):
    """Identical camera/IMU history, actuator FIFO, contacts and pre-step state."""
    p=s.p
    child=deepcopy(s,{id(s.world):s.world,id(p.m):p.m,id(p.d):copy(p.d)})
    terrain=child.driver.map
    terrain.history={id(track):(track,samples) for track,samples in terrain.history.values()}
    return child


def step(s):
    t=.02*s.p.tick
    s.command(dict(speed=2.2),t)
    s.step(t)


def approach(seed,rise,a,align):
    s=Session('fusion',world=course(seed,rise=rise),recovery_weights=(a,ZERO))
    while not s.terminal and s.p.tick<1300:
        # Fork before any terrain command or, for axle training, before
        # the first high edge can cause the learned residual to take effect.
        if align and s.obstacle.last['stage']=='align':
            break
        if not align and s.p.d.qpos[0]>=s.world.edges[0][0]-2.:
            break
        step(s)
    if s.terminal or s.p.tick>=1300 or s.recovery.events:
        raise RuntimeError(f'Unusable common prefix for {seed}')
    return s


def align_score(s):
    p=s.p
    metrics=[]
    while not s.terminal and p.tick<1250 and p.d.qpos[0]<s.world.edges[0][0]-.45:
        step(s)
        x=p.d.qpos[0]
        if x>=s.world.edges[0][0]-1.:
            r=p.d.xmat[p.b]
            metrics.append([abs(math.atan2(r[3],r[0])),abs(math.atan2(r[7],r[8])),
                            abs(p.pitch()),abs(p.d.qvel[5]),abs(p.d.qvel[0]-.68)])
    if not metrics:
        raise RuntimeError('No alignment samples')
    yaw,roll,pitch,rate,err=np.mean(metrics,axis=0)
    reward=-100*yaw-35*roll-18*pitch-2*rate-3*err
    return dict(reward=float(reward),yaw=math.degrees(yaw),roll=math.degrees(roll),
                pitch=math.degrees(pitch),rate=float(rate),speed_error=float(err))


def evaluate(s):
    p=s.p
    obs=_Trace(s,False)
    s.sensors.record=obs.record
    last_x=0.
    yaw=[]
    start=None
    while not s.terminal and p.tick<1480:
        step(s)
        x=p.d.qpos[0]
        if s.world.edges[0][0]-1.<=x<s.world.edges[0][0]-.45:
            yaw.append(abs(math.atan2(p.d.xmat[p.b,3],p.d.xmat[p.b,0])))
        if start is None and x>=s.world.edges[0][0]-.30:
            start=p.tick
        if p.tick%60==0:
            if x-last_x<.018:
                break
            last_x=x
    r=obs.metrics(p,not(s.terminal=='finish' and p.d.qpos[0]>=GOAL))
    details=obs.detail
    passed=int(r['complete'])
    active=sum(t['active']*t['crossed'] for t in details)
    full=passed*int(active==4)
    crossed=sum(t['crossed'] for t in details)
    air=impulse=support=clear=0.
    for t in details:
        for ax in ['front','rear']:
            air+=min(1.,t[ax+'_command_air_ms']/52.)
            impulse+=t[ax+'_upward_impulse_ns']
            support+=min(1.,t[ax+'_support_ms']/70.)
            z=t[ax+'_edge_mm']
            clear+=np.clip((z if z is not None else -12)/14.,-1.,1.)
    pitch=r['max_pitch_deg']
    err=abs((r['traverse_mps'] or 0.)-.68)
    reward=(185*passed+108*full+32*active+14*crossed+4*air+4*support+2.2*clear
            -min(68.,.30*impulse)-152*min(.6,err)-2.1*max(0.,pitch-14.)
            -20*(s.terminal=='fallen')-min(28.,max(0.,(p.tick-(start or p.tick)-128)*.38)))
    return dict(reward=float(reward),passed=passed,full=full,active=active,crossed=crossed,
                yaw=math.degrees(float(np.mean(yaw))) if yaw else None,pitch=pitch,
                speed=r['traverse_mps'],impulse=impulse,clearance_score=float(clear),
                terminal=s.terminal or 'timeout')


def trial(args):
    phase,seed,rise,variants=args
    align=phase=='alignment'
    src=approach(seed,rise,variants[0][0],align)
    rows=[]
    for a,t in variants:
        b=fork(src)
        b.recovery=Recovery((a,t))
        b.driver.lift.recovery=b.recovery
        rows.append(align_score(b) if align else evaluate(b))
    return rows


def batch(pool,phase,design,variants,log,i):
    tasks=[(phase,seed,rise,variants) for seed,rise in design]
    responses=list(pool.map(trial,tasks))
    for (seed,rise),rs in zip(design,responses,strict=True):
        for k,r in enumerate(rs):
            log.append(dict(iteration=i,layout=seed,rise=rise,member=k,**r))
    vals=np.array([[r['reward'] for r in rs] for rs in responses])
    score=vals.mean(0)+.30*np.sort(vals,axis=0)[:max(1,len(design)//4)].mean(0)
    return responses,score


def alignment(pool,out,rng):
    centre=START.copy()
    sigma=ALIGN_STD.copy()
    log=[]
    proposals=[]
    for i in range(3):
        z=rng.normal(size=(3,4))
        opts=np.vstack((centre,[70.6689011869143,3.28101382504365,2.5,.035],
                        centre+sigma*np.vstack((z,-z))))
        opts=np.clip(opts,[60.,0.,2.,0.],[580.,15.,8.,.035])
        proposals.append(opts)
        seeds=[28704,28711,28709,*map(int,rng.integers(40001,59999,3))]
        design=[(n,(.08,.07,.07,.08,.06,.05)[j]) for j,n in enumerate(seeds)]
        rows,score=batch(pool,'alignment',design,[(a,ZERO) for a in opts],log,i)
        best=np.argsort(-score)[:3]
        centre=opts[best].mean(0)
        sigma=.55*sigma+.45*opts[best].std(0)
        print('alignment',i,centre,'winner yaw',np.mean([r[best[0]]['yaw'] for r in rows]),flush=True)
        write_csv(out/'alignment.csv',log)
        np.savez(out/'alignment.npz',proposals=proposals,selected=centre)
    return centre


def search(pool,out,a,index,init,rounds):
    # Freeze the 70 mm knot while refining the taller branch. Interpolate
    # between knots on measured height at runtime, never on layout identity.
    rng=np.random.default_rng(SEED+index+1)
    rise=(.07,.08)[index]
    name=('middle','tall')[index]
    centre=init[index].copy()
    sigma=SIGMA.copy()*(.60 if index else 1.)
    record=[]
    proposals=[]
    options=[centre.copy()]
    def policies(ws):
        variants=[]
        for w in ws:
            t=init.copy()
            t[index]=w
            variants.append((a,t))
        return variants
    for i in range(rounds):
        noise=rng.normal(size=(4,len(centre)))
        opts=np.clip(np.vstack((centre,init[index],centre+sigma*np.vstack((noise,-noise)))),-LIMIT,LIMIT)
        proposals.append(opts)
        seeds=([28704,28711] if index else [28711,HARD[(2*i+2)%10],HARD[(2*i+5)%10]])
        seeds=list(dict.fromkeys(seeds))
        seeds.extend(map(int,rng.integers(40001,59999,6-len(seeds))))
        rows,score=batch(pool,name,[(n,rise) for n in seeds],policies(opts),record,i)
        best=np.argsort(-score)[:3]
        centre=.15*centre+.85*opts[best].mean(0)
        sigma=np.maximum(SIGMA*.13,.50*sigma+.50*opts[best].std(0))
        if i==rounds//2 or i==rounds-1:
            options.extend([centre.copy(),opts[best[0]].copy()])
        print(name,i,'active winner',sum(row[best[0]]['full'] for row in rows),'reward',round(score[best[0]],2),flush=True)
        write_csv(out/(name+'.csv'),record)
        np.savez(out/(name+'.npz'),proposals=proposals,options=options)
    seeds=(28704,28711,28831,*range(29400,29415)) if index else (*HARD,28831,28704,*range(29400,29412))
    validation=[]
    rows,score=batch(pool,name,[(seed,rise) for seed in seeds],policies(options),validation,rounds)
    write_csv(out/(name+'_validation.csv'),validation)
    table=[]
    for i in range(len(options)):
        def stats(key):
            return sum(r[i][key] for r in rows)
        critical=int(all(r[i]['full'] for seed,r in zip(seeds,rows,strict=True) if seed in (28704,28831)))
        table.append(dict(option=i,critical=critical,passed=stats('passed'),active=stats('full'),
                          steps=stats('active'),score=float(score[i])))
    winner=max(table,key=lambda r:(r['passed'],r['critical'],r['active'],r['steps'],r['score']))
    t=policies(options)[winner['option']][1]
    print(name,winner,flush=True)
    return t,dict(train=len(record),validation=len(validation),layouts=len(seeds),
                  selected=winner['option'],candidates=table)


def train(out,jobs,rounds,resume=False):
    out.mkdir(parents=True,exist_ok=resume)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if resume:
            a=np.load(out/'alignment.npz')['selected']
        else:
            a=alignment(pool,out,np.random.default_rng(SEED))
        elapsed=perf_counter()-start
        t=ZERO.copy()
        record=dict(seed=SEED,jobs=jobs,rounds=rounds,alignment_trials=144,
                    alignment_s=None if resume else elapsed)
        for index,name in enumerate(['middle','tall']):
            t,record[name]=search(pool,out,a,index,t,rounds)
            save(out/(name+'.json'),a,t)
    save(out/'policy.json',a,t)
    record['transfer_s']=perf_counter()-start-elapsed
    (out/'fit.json').write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6,choices=range(1,9))
    p.add_argument('--rounds',type=int,default=6,choices=range(3,31))
    p.add_argument('--reuse-alignment',action='store_true')
    args=p.parse_args()
    train(args.out,args.jobs,args.rounds,args.reuse_alignment)
