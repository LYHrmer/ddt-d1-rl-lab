"""Short-horizon CEM followed by full-course, paired candidate checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .drive_server import Session
from .mixed_eval import write_csv
from .range_audit import TARGETS, run
from .range_policy import INIT, LOW, HIGH, STD, save

SEED = 54123
ROUTE = 'quad_cross'


def segment(item):
    # Roll out from rest until beyond the fourth rock. Route geometry and
    # the stopping rule belong to the evaluator, not the controller.
    v,w = item
    s = Session(ROUTE,layout=52101,range_weights=w)
    speed_error,load_motion,rear_off,share = 0.,0.,0.,.5
    yaw=pitch=roll=offset=0.
    xs=[0.]
    for i in range(1,651):
        t = (i-1)*.02
        s.command(dict(speed=v),t)
        s.step(t)
        p,q = s.p,s.quad
        x,y = map(float,p.d.qpos[:2])
        xs.append(x)
        r = p.d.xmat[p.b]
        yaw = max(yaw,abs(math.degrees(math.atan2(r[3],r[0]))))
        pitch = max(pitch,abs(math.degrees(math.atan2(-r[6],math.hypot(r[7],r[8])))))
        roll = max(roll,abs(math.degrees(math.atan2(r[7],r[8]))))
        offset = max(offset,abs(y))
        f,b = sum(q.force[:2]),sum(q.force[2:])
        part = f/max(1.,f+b)
        load_motion += abs(part-share)
        share = part
        rear_off += .02*(b<20.)
        if i>=50:
            speed_error += (float(p.d.qvel[0])-v)**2
        if x>=5.2 or s.terminal or yaw>25. or offset>.35 or (i>=125 and x-xs[i-125]<.04):
            break
    stable = bool(x>=5.2 and not s.terminal and yaw<15. and pitch<12. and roll<12. and offset<.2)
    error = math.sqrt(speed_error/max(1,i-49))
    score = (1800*stable+400*min(1.,x/5.2)-10*yaw-12*pitch-5*roll-360*offset
             -40*max(0.,yaw-10.)-55*max(0.,pitch-8.)-900*error-220*rear_off-2*load_motion)
    return dict(seed=52101,speed=v,stable=stable,x=x,yaw=yaw,pitch=pitch,roll=roll,offset=offset,
                rear_free_s=rear_off,speed_rmse=error,reward=score)


def evaluate(pool,pop,speeds,g,log):
    rows = list(pool.map(segment,[(v,w) for v in speeds for w in pop]))
    for i,row in enumerate(rows):
        log.append(dict(gen=g,member=i%len(pop),**row))
    def rank(i):
        rr = rows[i::len(pop)]
        rewards = [r['reward'] for r in rr]
        return (sum(r['stable'] for r in rr[:2]),sum(r['stable'] for r in rr),
                .55*min(rewards)+.45*np.mean(rewards))
    return sorted(range(len(pop)),key=rank,reverse=True)


def validation_cases():
    # Include adjacent commands and older high-load layouts. Interleaved
    # 0.0025 m/s offsets and all 56xxx layouts are reserved for the audit.
    return TARGETS+[(ROUTE,52101,v,()) for v in
                    (.56,.565,.57,.575,.59,.595,.60,.605,.61,.615)]+[
        ('quad_rocks',43203,.68,()),('quad_rocks',46101,.6,())]


def full(item):
    (n,k,v,sw),weights=item
    r=run(n,k,v,weights=weights,detail=False,switches=sw)
    rear=sum(e['early'] for e in r['events'] if e['leg']>=2)
    return dict(rear=rear,**{key:r[key] for key in ('name','seed','speed','terminal','x','stable','speed_rmse',
                'yaw_deg','pitch_deg','roll_deg','max_y_m','early','targets','lifted')})


def rank_full(rows,member):
    margins=[min(12.-r['pitch_deg'],12.-r['roll_deg'],15.-r['yaw_deg']) for r in rows]
    reward=[-640*r['speed_rmse']-6*r['yaw_deg']-10*r['pitch_deg']-220*r['max_y_m']
            +200*(r['early']+r['rear'])/r['targets'] for r in rows]
    return dict(member=member,anchors=sum(r['stable'] for r in rows[:2]),stable=sum(r['stable'] for r in rows),
                early=sum(r['early'] for r in rows),rear=sum(r['rear'] for r in rows),
                margin=min(margins[:2]),score=.6*float(np.mean(reward))+.4*min(reward))


def train(out,jobs):
    out.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    rng=np.random.default_rng(SEED)
    history,log,validation,options=[],[],[],[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pop=np.clip(np.vstack([0.*INIT,INIT,INIT+STD*rng.normal(size=(22,len(INIT)))]),LOW,HIGH)
        order=evaluate(pool,pop,(.58,.62),0,log)
        history.append(pop)
        elite=pop[order[:4]]
        options.extend(elite[:3])
        mu,sigma=elite.mean(axis=0),.52*STD
        print('initial',order[:5],round(perf_counter()-start),flush=True)
        for g,near in enumerate(((.578,.622),(.582,.618),(.571,.604),(.588,.613)),1):
            z=rng.normal(size=(4,len(mu)))
            pop=np.clip(np.vstack((elite[0],mu,mu+sigma*np.vstack((z,-z)))),LOW,HIGH)
            order=evaluate(pool,pop,(.58,.62,*near),g,log)
            elite=pop[order[:3]]
            mu=.25*mu+.75*elite.mean(axis=0)
            sigma=np.maximum(.12*STD,.55*sigma+.45*elite.std(axis=0))
            options.append(next((w for w in elite if not any(np.array_equal(w,o) for o in options)),mu))
            history.append(pop)
            print('generation',g,order[:3],round(perf_counter()-start),flush=True)
            np.savez(out/'search.npz',probe=history[0],generations=history[1:],options=options)
            write_csv(out/'train.csv',log)
        cases=validation_cases()
        for i,r in enumerate(pool.map(full,[(c,w) for c in cases for w in options])):
            validation.append(dict(member=i%len(options),**r))
            if i%len(options)==len(options)-1:
                write_csv(out/'validation.csv',validation)
                print('validation',i+1,round(perf_counter()-start),flush=True)
    rankings=[rank_full(validation[j::len(options)],j) for j in range(len(options))]
    rankings.sort(key=lambda r:(r['anchors'],r['stable'],r['margin']>=3.,r['early']+r['rear'],
                                r['score'],r['margin']),reverse=True)
    save(out/'policy.json',options[rankings[0]['member']])
    result=dict(seed=SEED,jobs=jobs,train=len(log),selection=len(validation),elapsed_s=perf_counter()-start,
                candidates=rankings,chosen=rankings[0])
    (out/'fit.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('selected',rankings[0],round(result['elapsed_s'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    train(args.out,args.jobs)
