"""Paired CEM training for D1 pitch control and contact transfer on tall stairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .balance_policy import Balance,BOUND,save
from .fusion_audit import _Trace
from .fusion_world import GOAL
from .mixed_eval import write_csv
from .recovery_policy import load as previous
from .recovery_train import approach,step,fork

SEED=731694
ZERO=np.zeros_like(BOUND)
STD=np.array([.004,.006,.006,.008,.055,.066,.010,.09,.004,.027,.044,.033,.025,.46,.53,.022,.78,.46])
HARD=(30211,28837,28704)
DEV=(*HARD,0,*range(33401,33421))


@lru_cache(maxsize=5)
def prefix(seed):
    a,_=previous()
    # All proposals match the frozen controller before high-riser detection.
    s=approach(seed,.08,a,False)
    if s.recovery.events or s.terminal:
        raise ValueError('Branch must precede all swing adjustments')
    return s


def run(src,w):
    s=fork(src)
    s.balance=True
    s.driver.lift.recovery=s.recovery=Balance(w)
    p=s.p
    audit=_Trace(s,False)
    s.sensors.record=audit.record
    prior_x=0.
    tilt=[]
    limit=1430 if s.goal==GOAL else p.tick+540
    while not s.terminal and p.tick<limit:
        step(s)
        x=p.d.qpos[0]
        if s.world.edges[0][0]-.3<x<s.world.edges[-1][0]+.48:
            tilt.append(math.degrees(p.pitch()))
        if p.tick%60==0:
            if x-prior_x<.018:
                break
            prior_x=x
    m=audit.metrics(p,not(s.terminal=='finish' and p.d.qpos[0]>=s.goal))
    rows=audit.detail
    passed=int(m['complete'])
    active=sum(t['crossed']*t['active'] for t in rows)
    full=int(passed and active==len(rows))
    crossed=sum(t['crossed'] for t in rows)
    air=sum(min(1.,t[ax+'_command_air_ms']/60.) for ax in ('front','rear') for t in rows)
    last=rows[-1]['rear_command_air_ms']
    # Require genuine tread support at each change, not just an edge touch.
    support=sum(min(1.,t[ax+'_support_ms']/100.) for ax in ('front','rear') for t in rows)
    imp=[sum(t[ax+'_upward_impulse_ns'] for t in rows) for ax in ('front','rear')]
    gaps=[t[ax+'_edge_mm'] for ax in ('front','rear') for t in rows]
    low=sum(min(16.,max(0.,3.-(z if z is not None else -16))) for z in gaps)
    pitch=m['max_pitch_deg']
    rms=float(np.sqrt(np.mean(np.square(tilt)))) if tilt else 40.
    speed=m['traverse_mps'] or 0.
    reward=(310*passed+165*full+30*active+12*crossed+5*air+5*support+38*min(1.,last/72.)
            -5.4*pitch-3.2*rms-.48*low-.53*min(310.,sum(imp))-.15*min(250.,max(imp))
            -155*min(.5,abs(speed-.68))-180*max(0.,.615-speed)-45*(s.terminal=='fallen'))
    return dict(reward=float(reward),passed=passed,full=full,active=active,crossed=crossed,
                last_ms=last,front_ns=imp[0],rear_ns=imp[1],support=support,pitch=pitch,
                rms=rms,speed=speed,terminal=s.terminal or 'timeout')


def trial(args):
    seed,weights=args
    src=prefix(seed)
    return [run(src,w) for w in weights]


def compare(pool,seeds,weights,log,i):
    items=list(pool.map(trial,[(int(seed),weights) for seed in seeds]))
    for seed,rows in zip(seeds,items,strict=True):
        log.extend(dict(iteration=i,layout=int(seed),member=j,**r) for j,r in enumerate(rows))
    def field(key):
        return np.array([[r[key] for r in rs] for rs in items])
    value=field('reward')
    score=value.mean(0)+.34*np.sort(value,axis=0)[:max(1,len(seeds)//4)].mean(0)
    table=[]
    for j in range(len(weights)):
        table.append(dict(member=j,passed=int(field('passed')[:,j].sum()),full=int(field('full')[:,j].sum()),
                          anchors=int(field('full')[:len(HARD),j].sum()),score=float(score[j]),
                          pitch=float(field('pitch')[:,j].mean()),speed=float(field('speed')[:,j].mean()),
                          front=float(field('front_ns')[:,j].mean()),rear=float(field('rear_ns')[:,j].mean())))
    return table


def rank(r):
    return r['passed'],r['full'],r['anchors'],r['score']


def train(out,jobs,rounds):
    start=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(SEED)
    centre=ZERO.copy()
    sigma=STD.copy()
    generations=[]
    options=[ZERO.copy()]
    log=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(rounds):
            noise=rng.normal(size=(6,len(centre)))
            variants=np.vstack((ZERO,centre,centre+sigma*np.vstack((noise,-noise))))
            variants=np.clip(variants,-BOUND,BOUND)
            seeds=(*HARD,*rng.integers(65001,99000,4))
            table=compare(pool,seeds,variants,log,i)
            top=sorted(table,key=rank,reverse=True)[:4]
            elite=variants[[r['member'] for r in top]]
            centre=.14*centre+.86*elite.mean(0)
            sigma=np.maximum(STD*.18,.53*sigma+.47*elite.std(0))
            generations.append(variants)
            if i%2 or i==rounds-1:
                options.extend([centre.copy(),elite[0].copy()])
            print(i,top[0],flush=True)
            write_csv(out/'training.csv',log)
            np.savez(out/'search.npz',weights=generations,options=options)
        elapsed=perf_counter()-start
        val=[]
        candidates=compare(pool,DEV,options,val,rounds)
        write_csv(out/'validation.csv',val)
    # Prefer lower pitch and lower total edge support without losing full
    # successes, even if the continuous training score has competing terms.
    old=candidates[0]
    def select(r):
        improve=(r['pitch']<old['pitch'] and r['front']+r['rear']<old['front']+old['rear']
                 and abs(r['speed']-.68)<.065)
        return r['passed'],r['anchors'],r['full'],improve,r['score']
    chosen=max(candidates,key=select)
    save(out/'policy.json',options[chosen['member']])
    stats=dict(seed=SEED,jobs=jobs,rounds=rounds,train=len(log),validation=len(val),
               training_s=elapsed,total_s=perf_counter()-start,candidates=candidates,chosen=chosen)
    (out/'fit.json').write_text(json.dumps(stats,allow_nan=False,indent=2)+'\n')
    print('Selected',chosen,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=7)
    p.add_argument('--rounds',type=int,choices=range(2,41),default=10)
    args=p.parse_args()
    train(args.out,args.jobs,args.rounds)
