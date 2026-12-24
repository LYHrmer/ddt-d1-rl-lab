"""Fit a continuous four-leg recovery residual on closed-loop MuJoCo returns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .mixed_eval import write_csv
from .support_policy import INIT, LOW, HIGH, STD, save
from .support_audit import TARGETS, run
from .tempo_audit import changes
from .relay_audit import speed_changes

SEED = 52101
CROSS, ROCK, SPLIT = 'quad_cross','quad_rocks','quad_split'
ANCHOR = TARGETS[0]


def cases(gen):
    # Repeat the incident, jitter the approach and mix in an older
    # unstable stone approach or a high-speed regression.
    extra = [(ROCK,46103,.60,()), (ROCK,43202,.68,()), (CROSS,46111,.60,())]
    return [ANCHOR,(CROSS,52101,(.59,.61,.57)[gen],()),extra[gen]]


def checks():
    return [*TARGETS,(ROCK,46103,.60,()),(ROCK,43202,.68,()),(CROSS,46111,.6,()),
            (CROSS,50123,.67,changes()),(SPLIT,48131,.52,speed_changes(.52)),
            (ROCK,52104,.60,()), (CROSS,52101,.58,()),(CROSS,52101,.62,())]


def trial(item):
    (name,k,v,s),weights=item
    loads=[]
    def collect(sess):
        q=sess.quad
        loads.append((sum(q.force[:2]),sum(q.force[2:]),q.phase))
    row=run(name,k,v,switches=s,detail=False,callback=collect,weights=weights)
    f=np.array(loads[1:])
    share=f[:,0]/np.maximum(1.,f[:,:2].sum(axis=1))
    rear_free=f[:,1]<20.
    edges=np.diff(np.r_[False,rear_free,False].astype(int))
    longest=max(np.flatnonzero(edges<0)-np.flatnonzero(edges>0),default=0)
    rear=sum(e['early'] for e in row['events'] if e['leg']>=2)
    row.update(rear=rear, active=int((f[:,2]>0).sum()), rear_free_ms=int(20*longest),
               load_change=float(np.mean(abs(np.diff(share)))))
    # Penalize absolute displacement and the longest rear support interruption.
    score=(1500*row['passed']+650*row['stable']+150*min(1.,row['x']/row['goal'])
           +(400*row['early']+660*rear+160*row['lifted'])/row['targets']
           -850*row['speed_rmse']-440*row['load_change']-.45*row['rear_free_ms']
           -8*row['pitch_deg']-10*row['yaw_deg']-210*row['max_y_m'])
    return dict(seed=k,name=name,speed=v,switches=json.dumps(s,separators=(',',':')),reward=score,
                **{key:row[key] for key in ('terminal','stable','x','speed_rmse','yaw_deg','pitch_deg',
                   'max_y_m','early','rear','targets','active','rear_free_ms','load_change')})


def measure(pool,scenarios,pop,gen,log):
    rows=list(pool.map(trial,[(case,w) for case in scenarios for w in pop]))
    for i,row in enumerate(rows):
        log.append(dict(generation=gen,member=i%len(pop),**row))
    scores=[]
    for i in range(len(pop)):
        batch=rows[i::len(pop)]
        rewards=[r['reward'] for r in batch]
        scores.append(dict(member=i,anchor=batch[0]['stable'],stable=sum(r['stable'] for r in batch),
                           rear=sum(r['rear'] for r in batch),early=sum(r['early'] for r in batch),
                           score=float(.65*np.mean(rewards)+.35*min(rewards)),
                           critical=sum(r['stable'] for r in batch[:7])))
    return sorted(scores,key=lambda x:(x['anchor'],x['critical'],x['stable'],x['score']),reverse=True)


def train(out,jobs):
    start=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(SEED)
    records,validation,pops,options=[],[],{},[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pop=np.clip(np.vstack([INIT*0,INIT,INIT+STD*rng.normal(size=(30,len(INIT)))]),LOW,HIGH)
        pops['probe']=pop
        first=measure(pool,[ANCHOR],pop,0,records)
        elite=pop[[r['member'] for r in first[:3]]]
        options.extend(elite)
        mu,sigma=elite.mean(axis=0),STD*.50
        print('probe',sum(r['anchor'] for r in first),first[0],round(perf_counter()-start),flush=True)
        for i in range(3):
            z=rng.normal(size=(4,len(mu)))
            pop=np.clip(np.vstack([elite[0],mu,mu+sigma*np.vstack([z,-z])]),LOW,HIGH)
            pops[f'gen{i}']=pop
            table=measure(pool,cases(i),pop,i+1,records)
            elite=pop[[r['member'] for r in table[:3]]]
            mu=.25*mu+.75*elite.mean(axis=0)
            sigma=np.maximum(.13*STD,.55*sigma+.45*elite.std(axis=0))
            options.append(next((w for w in elite if not any(np.array_equal(w,o) for o in options)),mu))
            print(i,table[0],round(perf_counter()-start),flush=True)
            write_csv(out/'train.csv',records)
            np.savez(out/'search.npz',options=options,**pops)
        table=measure(pool,checks(),options,4,validation)
    write_csv(out/'validation.csv',validation)
    save(out/'policy.json',options[table[0]['member']])
    result=dict(seed=SEED,jobs=jobs,train=len(records),selection=len(validation),elapsed_s=perf_counter()-start,
                candidates=table,chosen=table[0])
    (out/'fit.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('selected',table[0],round(result['elapsed_s'],2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=parser.parse_args()
    train(args.out,args.jobs)
