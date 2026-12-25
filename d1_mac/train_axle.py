"""Search rollout rewards with repeated difficult transitions and protected successes."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import argparse
import json
import numpy as np
from .grip_axle import LIMIT, Axle
from .train_coord import prefix, watch, DT, ramp
from .grip_train import SPEC
from .grip_load_train import road
from .axle_cases import history

CACHE={}
SEED=809103

def init(cases):
    global CASES
    CASES=cases
    CACHE.clear()

def trial(job):
    i,w=job
    c=CASES[i]
    if i not in CACHE:
        CACHE[i]=prefix(c,Axle)
    s,a,start=deepcopy(CACHE[i])
    s.grip.axle_weights=w
    watch(s,a)
    surf=road(c['domain'])
    p=s.p
    err=peak=variation=blocked=overshoot=0.
    last=None
    positions=s.prefix_positions
    for k in range(start,start+265):
        cmd=ramp(c,(k-c['domain']['delay'])*DT)
        s.command(dict(speed=cmd),k*DT)
        if surf:surf(p)
        s.step(k*DT)
        x=float(p.d.qpos[0])
        positions.append(x)
        v=float(p.d.qvel[0])
        err+=(cmd-v)**2
        peak=max(peak,abs(p.pitch()*57.29578))
        fl,rl=s.grip.last[5:7]
        share=(fl-rl)/(fl+rl+75.)
        if last is not None:variation+=abs(share-last)
        last=share
        overshoot+=max(0.,abs(v-cmd)-.24)
        out=s.grip.applied_axle
        if out is not None:
            blocked+=max(0.,out[2]-4.)+.7*max(0.,out[5]-4.)
        if x>=SPEC['goal'] or peak>44 or s.terminal or (k>=125 and x-positions[-126]<.04):break
    active=sum(min(t.peak_command_air)>=20 and None not in t.cross_ms for t in a.stairs)
    support=sum(map(sum,a.upward.values()))
    passed=int(x>=SPEC['goal'] and peak<44 and all(None not in t.cross_ms for t in a.stairs))
    rmse=np.sqrt(err/(k-start+1))
    reward=52*passed+5*x+4*active-53*rmse-.023*support-.25*peak-.15*variation-.28*blocked-.9*overshoot
    return [passed,round(float(reward),4),int(active),round(float(rmse),4),round(float(support),3)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    cases=list(history())
    hard=[i for i,c in enumerate(cases) if not c['previous']['passed']]
    guards=[i for i,c in enumerate(cases) if c['previous']['passed']]
    assert len(hard)==26 and len(cases)==496
    falls=[i for i in hard if cases[i]['previous']['state']=='fallen']
    stalls=[i for i in hard if cases[i]['previous']['state']=='stall']
    rng.shuffle(falls)
    rng.shuffle(stalls)
    rng.shuffle(guards)
    mean=np.zeros_like(LIMIT)
    mean[[1,4,12,13,14,15,16,17]]=[-.045,-.045,1.35,1.35,.9,.9,.76,.5]
    sd=LIMIT*.46
    epochs=[]
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(cases,)) as pool:
        for epoch in range(12):
            x=np.clip(rng.normal(mean,sd,(13,len(mean))),-LIMIT,LIMIT)
            x[0]=mean
            ids=[falls[(3*epoch+j)%len(falls)] for j in range(3)]
            ids.extend(stalls[(2*epoch+j)%len(stalls)] for j in range(2))
            ids.append(guards[epoch])
            runs=iter(pool.map(trial,[(i,w) for w in x for i in ids]))
            records=[]
            for v in x:
                results=[next(runs) for _ in ids]
                scores=np.array([r[1] for r in results])
                score=scores.mean()+.20*scores.min()
                records.append(dict(action=v.tolist(),rollouts=results,score=round(float(score),5)))
            records.sort(key=lambda r:-r['score'])
            elite=np.asarray([row['action'] for row in records[:5]])
            mean=.23*mean+.77*elite.mean(0)
            sd=np.maximum(.08*LIMIT,.32*sd+.68*elite.std(0))
            epochs.append(dict(cases=ids,records=records))
            print(epoch,records[0]['score'],[r[0] for r in records[0]['rollouts']],flush=True)
            (args.out/'epochs.json').write_text(json.dumps(dict(seed=SEED,epochs=epochs)))
if __name__=='__main__':main()
