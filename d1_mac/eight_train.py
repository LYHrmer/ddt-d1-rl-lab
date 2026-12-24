"""Reward-weighted population search on D1 80 mm stair approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .curriculum_audit import _template,route_world
from .continuous_terrain import score,START,DT
from .d435_run import digest
from .efficient_rollout import begin,finish,fork
from .eight_policy import AxleTransfer,BASELINE,VERSION,SHAPE,BOUND,save,validate
from .mixed_eval import write_csv

SEED = 265038
SIGMA = np.array([.005,.007,.008,.010,.09,.09,1.0,.9,.032,.035,.027,.035,1.25,.008,.054,.035])


@lru_cache(maxsize=1)
def parent():
    with np.load(BASELINE,allow_pickle=False) as data:
        return dict(data)


def sample(rng,v,*,noise=True,variable=True,mixed=False):
    x = 6.3 if mixed else 2.
    length = 9.4 if mixed else 5.
    gaps = tuple(map(float,rng.uniform(.265,.345,3))) if variable else (.30,)*3
    m = dict(route='mixed_80' if mixed else 'stairs_80',kind='mixed' if mixed else 'stairs',
             grade_deg=float(rng.uniform(-8.,8.)) if mixed else 0.,layout=int(rng.integers(10000000,99999999)),
             speed=float(v),start=float(rng.uniform(-.35,.35)),seed=int(rng.integers(41,44)),
             heights_m=(.08,)*4,gaps_m=gaps,drive_m=length,risers=4,brake_tick=START+round(length/v/DT),
             window_start_m=x-.25,window_end_m=x+sum(gaps)+.25)
    if noise:
        m['sensor_seed'] = int(rng.integers(271000000,280000000))
    return m


def measure(run,m):
    row,steps = finish(run)
    item = score(m,row,steps)
    hit,active,park = (item[k] for k in ('hit','active_pass','park_pass'))
    impulse = sum(s[a+'_upward_impulse_ns'] for s in steps for a in ('front','rear'))
    lifts = sum(s[a+'_active'] for s in steps for a in ('front','rear'))
    air = sum(min(1.,s[a+'_command_air_ms']/40.) for s in steps for a in ('front','rear'))
    support = sum(min(1.,s[a+'_support_ms']/70.) for s in steps for a in ('front','rear'))
    crossed = sum(s['crossed'] for s in steps)
    err = min(.45,abs(item['traverse_ratio']-1.)) if item['traverse_ratio'] is not None else .45
    pitch = item['max_pitch_deg']
    reward = (65*hit+75*park+23*active+15*row['steps_active']+7*lifts+4*air+2*support
              +6*crossed-185*err-1.25*max(0.,pitch-17.)-30*row['term']-min(55.,.36*impulse))
    return dict(hit=hit,active=active,park=park,steps=row['steps_active'],lifts=lifts,pitch=pitch,
                error=err,term=row['term'],impulse=impulse,crossed=crossed,reward=reward)


def trial(task):
    m,variants = task
    world,audit = route_world(m)
    meta = dict(m,scenario='sensor' if 'sensor_seed' in m else 'clean',noise_seed=m['layout'])
    run = begin(meta,audit,template=partial(_template,BASELINE),world=world,drive_m=m['drive_m'])
    actor = run.driver.driver.lift.handover = AxleTransfer(dict(parent(),eight=variants[0],eight_version=VERSION))
    while not run.term and run.p.tick<run.brake+60 and not actor.cues:
        if run.p.tick%40==0:
            snapshot = fork(run)
        wheel,action,*_ = run.observe()
        run.advance(wheel,action)
    rows = [measure(run,m)]
    if not actor.cues:
        return rows*len(variants)
    for i,w in enumerate(variants[1:],1):
        child = snapshot if i==len(variants)-1 else fork(snapshot)
        child.driver.driver.lift.handover.eight = validate(w)
        rows.append(measure(child,m))
    return rows


def batch(pool,specs,weights):
    # Split candidates over processes, reducing long tails on mixed routes.
    block = max(2,min(6,(len(weights)+2)//3))
    tasks = [(m,weights[j:j+block]) for m in specs for j in range(0,len(weights),block)]
    results = [r for group in pool.map(trial,tasks) for r in group]
    return [results[i*len(weights):(i+1)*len(weights)] for i in range(len(specs))]


def start(high):
    x = np.zeros(SHAPE[1])
    if high:
        x[14],x[15] = .16,-.08
    else:
        x[3],x[8],x[14] = .003,.01,.035
    return x


def population(pool,rng,high,rounds,logs,out):
    # Cross-entropy policy search. Each population member sees the same
    # random starts, tread lengths, sensor errors and policy prior seeds.
    centre = start(high)
    sigma = SIGMA.copy()
    options = [centre.copy(),np.zeros_like(centre)]
    band = 'fast' if high else 'normal'
    if high:
        for front,rear,knee,lead in [(0.,.23,0.,0.),(.08,.08,0.,.018),(.04,.15,-.055,.012)]:
            x = centre.copy()
            x[[8,14,15,3]] = [front,rear,knee,lead]
            options.append(x)
    for step in range(rounds):
        noise = rng.standard_normal((8,len(centre)))
        proposals = np.clip(centre+np.concatenate([noise,-noise])*sigma,-BOUND,BOUND)
        proposals = np.vstack((centre,start(high),proposals))
        if not step and high:
            proposals[2:5] = options[2:]
        if high:
            speeds = rng.uniform([.692,.728,.750,.762,.775,.787],[.727,.75,.762,.775,.787,.800])
        else:
            speeds = rng.uniform([.45,.498,.54,.58,.61,.65],[.498,.54,.58,.61,.65,.70])
        specs = [sample(rng,v,noise=(i+step)%3==0,variable=(i+step)%3==1)
                 for i,v in enumerate(speeds)]
        arms = [np.tile(x,(SHAPE[0],1)) for x in proposals]
        results = batch(pool,specs,arms)
        for m,rs in zip(specs,results,strict=True):
            logs.extend(dict(band=band,update=step+1,candidate=i,**m,sensor_key=m.get('sensor_seed',0),**r)
                        for i,r in enumerate(rs))
        rewards = np.array([[r['reward'] for r in rs] for rs in results])
        value = rewards.mean(0)+.20*np.sort(rewards,axis=0)[:2].mean(0)
        elite = proposals[np.argsort(-value)[:5]]
        centre = .35*centre+.65*elite.mean(0)
        sigma = np.maximum(SIGMA*.24,.55*sigma+.45*elite.std(0))
        if (step+1)%3==0 or step+1==rounds:
            options.extend([centre.copy(),elite[0].copy()])
        print(band,step+1,'hit/park',
              [[sum(rs[i][k] for rs in results) for k in ('hit','park')] for i in (0,int(value.argmax()))],
              'score',round(value.max(),1),flush=True)
        np.savez(out/(band+'.npz'),options=np.array(options),centre=centre,sigma=sigma)
    return np.array(options)


def choose(pool,dev,weights,tags,out,label):
    results = batch(pool,dev,weights)
    records = []
    for m,rs in zip(dev,results,strict=True):
        meta = dict(m,sensor_seed=m.get('sensor_seed',None))
        records.extend(dict(**meta,candidate=k,**r) for k,r in zip(tags,rs,strict=True))
    write_csv(out/(label+'.csv'),records)
    scores = []
    for k in tags:
        group = [r for r in records if r['candidate']==k]
        totals = {t:sum(r[t] for r in group) for t in ('hit','park','active','term','steps','reward')}
        complete = [r for r in group if r['park']]
        imp = sum(r['impulse'] for r in complete)/len(complete) if complete else 999.
        totals['impulse'] = float(imp)
        totals['value'] = (6*totals['hit']+5*totals['park']+1.5*totals['active']
                           -4*totals['term']+.28*totals['steps']+.005*totals['reward']-.025*imp)
        scores.append(totals)
        print(label,k,*(totals[t] for t in ('hit','park','term','steps')),round(imp,1),flush=True)
    return max(range(len(weights)),key=lambda i:scores[i]['value']),scores


def train(out,jobs,high_rounds,normal_rounds):
    out.mkdir(parents=True,exist_ok=False)
    t = perf_counter()
    rng = np.random.default_rng(SEED)
    logs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        fast = population(pool,rng,True,high_rounds,logs,out)
        normal = population(pool,rng,False,normal_rounds,logs,out)
        for r in logs:
            r.pop('sensor_seed',None)
        write_csv(out/'training.csv',logs)
        learn = perf_counter()-t
        validation = np.random.default_rng(SEED+1)
        def design(lo,hi,n,offset):
            return [sample(validation,lo+(hi-lo)*(i+validation.random())/n,
                          noise=i%2==1,variable=(i+offset)%3==0,mixed=i%8==7) for i in range(n)]
        def pick(opts,lo,hi,label):
            weights = [np.tile(x,(SHAPE[0],1)) for x in opts]
            j,scores = choose(pool,design(lo,hi,18,1),weights,list(range(len(opts))),out,label)
            return j,scores
        i,speed_scores = pick(fast,.70,.8,'high_dev')
        j,other_scores = pick(normal,.45,.69,'low_dev')
        h,l = fast[i],normal[j]
        choices = {'parent':np.zeros(SHAPE),'shared':np.array([h,h,h]),
                   'joint':np.array([l,l,h]),'gradual':np.array([l,.5*(l+h),h]),
                   'high_only':np.array([h*0,h*0,h])}
        dev = design(.45,.69,16,0)+design(.69,.8,24,1)
        best,scores = choose(pool,dev,list(choices.values()),list(choices),out,'selection')
        key = list(choices)[best]
        for tag,w in choices.items():
            save(out/(tag+'.npz'),w)
        save(out/'final.npz',choices[key])
    report = dict(seed=SEED,jobs=jobs,rounds=[high_rounds,normal_rounds],train=len(logs),
                  development=18*(len(fast)+len(normal))+len(choices)*len(dev),
                  fast=i,normal=j,fast_scores=speed_scores,normal_scores=other_scores,
                  selected=key,scores=dict(zip(choices,scores)),train_s=learn,elapsed_s=perf_counter()-t,
                  before_sha256=digest(BASELINE),after_sha256=digest(out/'final.npz'))
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(key,report['elapsed_s'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--high-rounds',type=int,default=12)
    p.add_argument('--normal-rounds',type=int,default=6)
    args = p.parse_args()
    train(args.out,args.jobs,args.high_rounds,args.normal_rounds)
