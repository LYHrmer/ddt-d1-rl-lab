"""Native low-grip joint CEM and progressive selection using MuJoCo snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .grip_joint import Joint,LIMIT,ROOT,VERSION
from .grip_brake import Transfer
from .grip_train import Session,apply_domain,DT,run
from .grip_load_train import road
from .split_audit import SupportAudit

SEED=831544


def archive():
    data=json.loads((ROOT.parent/'grip_wide/evaluation.json').read_text())
    extra=json.loads((ROOT.parent/'stair_wide/transfer.json').read_text())
    cases=data['history']+data['held']
    cases.extend(dict(domain=c['domain'],index='steady'+str(c['index']), command=c['start'],
                      group='steady',current=c['wide']) for c in extra['rows'] if c['group']=='steady')
    if len(cases)!=821 or sum(not c['current']['passed'] for c in cases)!=20:
        raise ValueError('Unexpected d90ff48 development suite')
    return cases


def init_worker(path):
    global cache,cases,failed,starts
    cache=path
    cases=archive()
    failed=[i for i,c in enumerate(cases) if not c['current']['passed']]
    starts={}


def collect(i):
    c=cases[i]
    rec=[]
    class Record(Transfer):
        def step(self,body,speed,edges,delta,axle,force):
            out=super().step(body,speed,edges,delta,axle,force)
            rec.append(min((x for x,h in edges if x>-.20 and .073<h<.125),default=1.))
            return out
    d=c['domain']
    r=run((d,c['command'],True,False),controller=lambda _:Record(),road=road(d),audit=True,stage_detail=True)
    for k,v in r.items():
        if k in c['current'] and c['current'][k]!=v:
            raise ValueError((i,k,v,c['current'][k]))
    np.save(cache/f'{i}.npy',np.array(rec))
    return i,r


def checkpoint(i):
    """Roll the frozen predecessor up to five ticks before the earliest intervention."""
    c=cases[i]
    d,cmd=c['domain'],c['command']
    a=np.load(cache/f'{i}.npy')
    start=int(np.flatnonzero(a<.18)[0])+d['delay']-5
    s=Session('stairs_80')
    apply_domain(s.p,d)
    s.grip=Joint(np.zeros(14))
    surface=road(d)
    for j in range(start):
        if j>=d['delay']:
            s.command(dict(speed=cmd),j*DT)
        if surface:surface(s.p)
        s.step(j*DT)
    if s.grip.handoffs:raise ValueError('Unexpected intervention',i,start)
    return s,start,cmd,d


def rollout(job):
    """Fast search score. The formal benchmark runs all four risers from rest."""
    i,weights=job
    if i not in starts:starts[i]=checkpoint(i)
    s,start,cmd,d=deepcopy(starts[i])
    s.grip.weights=weights
    p=s.p
    profile=s.world.profile
    edges=[(x,z) for (x0,z0),(x,z) in zip(profile,profile[1:]) if x==x0 and z>z0]
    monitor=SupportAudit(p,edges,1<<30)
    original=s.sensors.record
    def track(plant,action):
        original(plant,action)
        monitor.record(plant,action)
    s.sensors.record=track
    surface=road(d)
    peak,err,vmin=0.,0.,2.
    for j in range(start,start+230):
        s.command(dict(speed=cmd),j*DT)
        if surface:surface(p)
        s.step(j*DT)
        peak=max(peak,abs(p.pitch()*57.29578))
        v=p.d.qvel[0]
        vmin=min(v,vmin)
        err+=(v-cmd)**2
        x=p.d.qpos[0]
        if peak>36 or v<-.65 or x>=3.35:break
    ok=x>=3.35 and peak<33
    phi=sum(map(sum,monitor.upward.values()))
    active=sum(min(t.peak_command_air)>=20 and None not in t.cross_ms for t in monitor.stairs)
    return round(float(30*ok+5*x+.5*vmin-peak*.15-5*np.sqrt(err/(j-start+1))-.048*phi+2.8*active),3)


def fit(pool,seed=SEED,n=14,steps=11):
    rng=np.random.default_rng(seed)
    mean=np.zeros(14)
    mean[[2,5,8,11]]=1.1
    mean[4]=-.13
    sd=LIMIT*.44
    hard=np.array(failed)
    hist=[]
    retain=[]
    for t in range(steps):
        if t%4==0:rng.shuffle(hard)
        pos=hard[(t%4)*5:(t%4+1)*5].tolist()
        a=np.clip(rng.normal(mean,sd,(n,14)),-LIMIT,LIMIT)
        a[0]=mean
        for k,r in enumerate(retain):a[k+1]=r
        scores=np.array(list(pool.map(rollout,[(i,w) for w in a for i in pos]))).reshape(n,len(pos))
        vals=scores.mean(1)+.33*scores.min(1)
        elite=np.argsort(-vals)[:4]
        retain=a[elite[:2]]
        mean=.22*mean+.78*a[elite].mean(0)
        sd=np.maximum(.08*LIMIT,.40*sd+.60*a[elite].std(0))
        hist.append(dict(pos=pos,w=a.tolist(),scores=scores.tolist(),elite=elite.tolist()))
        (cache/'first.json').write_text(json.dumps(hist))
        print(t,pos,(scores>20).sum(0),scores[elite[0]].round(),mean.round(2),flush=True)
    return hist


def shortlist(logs):
    picks={}
    for t,y in enumerate(logs):
        for j,z in enumerate(y['w']):
            key=tuple(z)
            q=picks.setdefault(key,dict(idx=(t,j),s={},wins=0))
            q['s'].update(zip(y['pos'],y['scores'][j]))
            if j in y['elite']:q['wins']+=1
    return {k:q for k,q in picks.items() if q['wins'] and min(q['s'].values())>20}


def screen(pool,logs):
    picks=shortlist(logs)
    guards=[i for i,c in enumerate(cases) if c['command']<.60 and i not in failed]
    def grade(i):
        row=cases[i]['current']
        return row['upward_Ns']+6.*row['peak_pitch_deg']-14.*row['active_steps']
    guards.sort(key=grade,reverse=True)
    history=[]
    # rotate through all early closing and late return failures.
    groups=[[752,792,601,599,612,762,637,820],failed+guards[:8],failed+guards[:45],failed+guards]
    for r,ids in enumerate(groups):
        jobs=[(i,k) for i in ids for k,entry in picks.items() if i not in entry['s']]
        print('jobs',len(jobs),len(picks),flush=True)
        result=pool.map(rollout,[(i,np.asarray(k)) for i,k in jobs])
        for (i,k),val in zip(jobs,result):
            picks[k]['s'][i]=val
        def rank(k):
            items=picks[k]['s']
            return (sum(v<20 for i,v in items.items()),sum(v<20 for i,v in items.items() if i in failed),-np.mean(list(items.values())))
        keys=sorted(picks,key=rank)
        print(r,[(picks[k]['idx'],tuple(np.round(rank(k),2).tolist()),[i for i,v in picks[k]['s'].items() if v<20][:6]) for k in keys[:5]],flush=True)
        history.append([dict(w=list(k),idx=picks[k]['idx'],s=dict(picks[k]['s'])) for k in keys])
        (cache/'screen.json').write_text(json.dumps(history))
        picks={k:picks[k] for k in keys[:[9,3,1,1][r]]}
    return history


def publish(out,logs,history):
    top=history[-1][0]
    active=sum(c['command']<.60 for c in cases)
    if sorted(int(i) for i in top['s'])!=[i for i,c in enumerate(cases) if c['command']<.60]:
        raise ValueError('Incomplete final check')
    rows={tuple(w):set() for y in logs for w in y['w']}
    for y in logs:
        for w in y['w']:
            rows[tuple(w)].update(y['pos'])
    count=0
    for stage in history:
        for t in stage:
            prior=rows[tuple(t['w'])]
            count+=len(set(map(int,t['s']))-prior)
            prior.update(map(int,t['s']))
    result=dict(seed=SEED,reference='d90ff48',failures=failed,eligible=active,
                search_rollouts=sum(len(y['w'])*len(y['pos']) for y in logs),
                screening_rollouts=count,epochs=logs,screen=history,winner=top['idx'])
    out.mkdir(exist_ok=True,parents=True)
    (out/'training.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    (out/'policy.json').write_text(json.dumps(dict(version=VERSION,control=top['w']),indent=2)+'\n')
    print(result['search_rollouts'],count,active,top['idx'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    init_worker(args.cache)
    with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(args.cache,)) as pool:
        for _ in pool.map(collect,range(len(cases))):
            pass
        logs=fit(pool)
        history=screen(pool,logs)
    publish(args.out,logs,history)


if __name__=='__main__':
    main()
