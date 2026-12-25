"""CEM search for a single timing, support and propulsion action on slowing ramps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .grip_brake import Transfer
from .grip_coord_action import coordinate, LIMIT, ROOT
from .grip_train import Session, DT, apply_domain, samples
from .grip_load_train import road
from .split_audit import SupportAudit

SEED=382519
CACHE={}


def archive():
    data=json.loads((ROOT.parent/'stair_wide/transfer.json').read_text())
    return [r for r in data['rows'] if r['group']=='brake']


def random_cases(seed,n,moving=False):
    rng=np.random.default_rng(seed)
    for i,d in enumerate(samples(rng,n)):
        start,end=rng.uniform(.62,.80),rng.uniform(.45,.59)
        onset=rng.uniform(1.65,2.5)/start
        duration=rng.uniform(.55,1.50)
        if moving:
            d.update(mu=rng.uniform(.70,.92),low=rng.uniform(.35,.45),offset=rng.uniform(-.15,.15),
                     mode='smooth' if i%2==0 else 'patch')
        yield dict(group='moving' if moving else 'fresh',index=i,domain=d,start=start,end=end,
                   onset_s=onset,duration_s=duration)


def ramp(c,t):
    return c['start']+(c['end']-c['start'])*min(1.,max(0.,(t-c['onset_s'])/c['duration_s']))


class Warm(Transfer):
    def reset(self):
        super().reset()
        self.coord_count=0

    def step(self,body,speed,edges,delta,axle,force):
        base=super().step(body,speed,edges,delta,axle,force)
        return coordinate(self,base,base,body,speed,edges,force,self.coord_w)


def init(cases):
    global CASES
    CASES=cases
    CACHE.clear()


def watch(s,a):
    original=s.sensors.record
    def track(plant,action):
        original(plant,action)
        if plant.d.qpos[0]>a.stairs[0].x-.70:
            a.record(plant,action)
    s.sensors.record=track
    return original


def prefix(c,policy=Warm):
    d=c['domain']
    s=Session('stairs_80')
    apply_domain(s.p,d)
    s.grip=policy()
    s.grip.coord_w=np.zeros_like(LIMIT)
    profile=s.world.profile
    edges=[(x,z) for (x0,z0),(x,z) in zip(profile,profile[1:]) if x==x0 and z>z0]
    audit=SupportAudit(s.p,edges,1<<30)
    prev=watch(s,audit)
    surface=road(d)
    delay=d['delay']
    start=delay+int(c['onset_s']/DT)+1
    s.prefix_positions=[]
    for i in range(start):
        if i>=delay:
            s.command(dict(speed=c['start']),i*DT)
        if surface:surface(s.p)
        s.step(i*DT)
        s.prefix_positions.append(float(s.p.d.qpos[0]))
    s.sensors.record=prev
    if s.grip.coord_count:
        raise ValueError('Candidate already acted before checkpoint')
    return s,audit,start


def trial(job):
    index,w=job
    c=CASES[index]
    d=c['domain']
    if index not in CACHE:
        CACHE[index]=prefix(c)
    s,a,start=deepcopy(CACHE[index])
    s.grip.coord_w=w
    watch(s,a)
    surf=road(d)
    p=s.p
    peak=err=0.
    for j in range(start,start+240):
        cmd=ramp(c,(j-d['delay'])*DT)
        s.command(dict(speed=cmd),j*DT)
        if surf:surf(p)
        s.step(j*DT)
        pitch=abs(float(p.pitch()))*57.29578
        peak=max(peak,pitch)
        v=float(p.d.qvel[0])
        err+=(v-cmd)**2
        x=float(p.d.qpos[0])
        if x>=3.52 or peak>40 or v<-.7 or s.terminal:break
    stages=[min(t.peak_command_air)>=20 and None not in t.cross_ms for t in a.stairs]
    active=sum(stages)
    impulse=sum(map(sum,a.upward.values()))
    active_support=sum(sum(a.upward[t]) for t,b in zip(a.stairs,stages) if b)
    success=x>=3.52 and peak<36
    rmse=np.sqrt(err/(j-start+1))
    reward=27*success+5*x+2.6*active-.035*impulse-.018*active_support-10*rmse-.18*peak
    return [int(success),round(float(reward),4),active,round(float(impulse),3),round(float(peak),3)]


def search(pool,hard,guard):
    rng=np.random.default_rng(SEED)
    mean=np.zeros_like(LIMIT)
    mean[[5,8]]=-.058
    mean[[6,9]]=.75
    sd=LIMIT*.43
    history=[]
    for epoch in range(14):
        batch=np.clip(rng.normal(mean,sd,(15,len(mean))),-LIMIT,LIMIT)
        batch[0]=mean
        indices=[hard[(epoch*3+j)%len(hard)] for j in range(4)]
        indices.extend([guard[epoch%len(guard)],48+epoch])
        trials=iter(pool.map(trial,[(i,w) for w in batch for i in indices]))
        records=[]
        for w in batch:
            scores=[next(trials) for _ in indices]
            return_=[r[1] for r in scores]
            fitness=float(np.mean(return_)+.28*min(return_))
            records.append(dict(weights=w.tolist(),fitness=fitness,results=scores))
        records.sort(key=lambda r:-r['fitness'])
        elite=np.asarray([row['weights'] for row in records[:5]])
        mean=.24*mean+.76*elite.mean(0)
        sd=np.maximum(.09*LIMIT,.37*sd+.63*elite.std(0))
        history.append(dict(indices=indices,records=records))
        print(epoch,round(records[0]['fitness'],3),[s[0] for s in records[0]['results']],flush=True)
        yield history


def screen(pool,epochs,hard,guard):
    batch=[row for e in epochs for row in e['records'][:2]]
    ids=hard+guard[:5]
    trials=iter(pool.map(trial,[(i,row['weights']) for row in batch for i in ids]))
    scores=[]
    for k,row in enumerate(batch):
        res=[next(trials) for i in ids]
        scores.append(dict(k=k,weights=row['weights'],passed=sum(r[0] for r in res),
                           reward=sum(r[1] for r in res),results=res))
    scores.sort(key=lambda r:(-r['passed'],-r['reward']))
    print('screen',[(r['k'],r['passed']) for r in scores[:7]],flush=True)
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cases=archive()
    hard=[r['index'] for r in cases if not r['wide']['passed']]
    guard=[r['index'] for r in cases if r['wide']['passed']]
    assert len(hard)==11 and len(cases)==48
    train=cases+list(random_cases(SEED+1,14))
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(train,)) as pool:
        for epochs in search(pool,hard,guard):
            (args.out/'epochs.json').write_text(json.dumps(epochs))
        scores=screen(pool,epochs,hard,guard)
        (args.out/'screen.json').write_text(json.dumps(scores))


if __name__=='__main__':
    main()
