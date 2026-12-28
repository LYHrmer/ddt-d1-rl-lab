"""Search rollout rewards with repeated difficult transitions and protected successes."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import argparse
import json
import numpy as np
from .grip_phase import LIMIT, Phase
from .train_coord import prefix, watch, DT, ramp
from .grip_train import SPEC
from .grip_load_train import road
from .phase_cases import ROOT

CACHE={}
SEED=3947281

def init(cases,gate):
    global CASES,GATE
    GATE=gate
    CASES=cases
    CACHE.clear()

def trial(job):
    i,w=job
    c=CASES[i]
    if i not in CACHE:
        CACHE[i]=prefix(c,Phase)
    s,a,start=deepcopy(CACHE[i])
    s.grip.phase_action=w
    s.grip.threshold=GATE
    watch(s,a)
    surf=road(c['domain'])
    p=s.p
    err=peak=variation=overshoot=0.
    blocked=np.zeros(4)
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
        out=s.grip.applied_phase
        if out is not None:
            if s.grip.braking>=.01 and s.grip.coord_gain>0:
                for j,value in enumerate((out[2],-out[2],out[5],-out[5])):
                    blocked[j]+=max(0.,value-3.7)**2+.6*(value>=4.99)
        if x>=SPEC['goal'] or peak>44 or s.terminal or (k>=125 and x-positions[-126]<.04):break
    active=sum(min(t.peak_command_air)>=20 and None not in t.cross_ms for t in a.stairs)
    support=sum(map(sum,a.upward.values()))
    passed=int(x>=SPEC['goal'] and peak<44 and all(None not in t.cross_ms for t in a.stairs))
    rmse=np.sqrt(err/(k-start+1))
    reward=100*passed+11*x+6*active+13*(active==4)-105*rmse-.022*support-.41*peak-.15*variation-.13*blocked.sum()-.12*blocked.max()-1.3*overshoot
    return [passed,round(float(reward),4),int(active),round(float(rmse),4),round(float(support),3),blocked.round(3).tolist()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    cases=json.loads((args.out/'wheel.json').read_text())
    risk=json.loads((ROOT/'risk.json').read_text())
    peaks=json.loads((args.out/'peaks.json').read_text())
    gate=risk['gate']
    lost=[i for i,c in enumerate(cases) if c['default']['passed'] and not c['previous']['passed']]
    urgent=[i for i in lost if not cases[i]['wheel']['passed']]
    assert len(lost)==27 and urgent
    # Replay CL48 and NV43 as regressions, with all previous losses rotating
    # through the training curriculum whether they still fail or not.
    not_fixed=[i for i,c in enumerate(cases) if not c['wheel']['passed']]
    falls=[i for i in not_fixed if cases[i]['wheel']['state']=='fallen' and i not in urgent]
    stalls=[i for i in not_fixed if cases[i]['wheel']['state']=='stall']
    guards=[i for i,c in enumerate(cases) if c['wheel']['passed'] and peaks[i]>=gate and i not in lost]
    for group in (guards,falls,stalls):rng.shuffle(group)
    mean=np.zeros_like(LIMIT)
    mean[[0,1,2,5,7,13]]=[1.35,.30,.4,-.035,.035,.91]
    sd=LIMIT*.5
    epochs=[]
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(cases,gate)) as pool:
        for epoch in range(12):
            x=np.clip(rng.normal(mean,sd,(11,len(mean))),-LIMIT,LIMIT)
            x[0]=mean
            x[:,13]=abs(x[:,13])
            ids=[urgent[epoch%len(urgent)],falls[epoch%len(falls)],stalls[epoch%len(stalls)]]
            ids.append(guards[epoch%len(guards)])
            ids.extend(lost[epoch::12])
            ids=list(dict.fromkeys(ids))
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
            (ROOT/'training.json').write_text(json.dumps(dict(seed=SEED,gate=gate,epochs=epochs)))
if __name__=='__main__':main()
