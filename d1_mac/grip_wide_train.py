"""Fit a multi-speed load predictor and search braking transfers on physics rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .grip_wide import ROOT, VERSION, network, scales


def archive():
    base=ROOT.parent
    prev=json.loads((base/'grip_adaptive/evaluation.json').read_text())
    confirm=json.loads((base/'stair_adaptive/confirmation.json').read_text())
    rows=prev['history']+prev['held']+confirm['cases']
    if len(rows)!=597 or sum(not c['new']['passed'] for c in rows)!=15:
        raise ValueError('Changed 09c27a4 stair archive')
    return rows


def training_data(cases,cache):
    x,y=[],[]
    for i,c in enumerate(cases):
        a=np.load(cache/f'{i}.npy')
        j=np.flatnonzero(a[:-2,0])
        prev=a[:,[0,*range(1,24),25,27,28]]
        prev[:,0]=c['command']
        x.append(np.column_stack([prev[j],prev[np.maximum(j-1,0)]]))
        y.append(.5*(a[j+1,5:7]+a[j+2,5:7]))
    return np.vstack(x),np.vstack(y)


def fit(cases,cache):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(241908)
    x,y=training_data(cases,cache)
    mean=x.mean(0)
    scale=1./np.maximum(x.std(0),.01)
    a=torch.tensor((x-mean)*scale,dtype=torch.float32)
    y=torch.tensor(y/[500.,500.],dtype=torch.float32)
    net=nn.Sequential(nn.Linear(54,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    report=[]
    for epoch in range(50):
        if epoch in (26,40):
            opt.param_groups[0]['lr']*=.4
        for k in torch.randperm(len(a)).split(512):
            p=net(a[k])
            err=(p[:,:2]-y[k]).abs()
            target=err.detach().mean(1)*5.
            loss=(err+.25*err.square()).mean()+.04*(p[:,2]-target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch%5==4:
            with torch.no_grad():
                z=net(a)
                report.append([epoch+1,500*float((z[:,:2].clamp(min=0)-y).abs().mean()),100*float(z[:,2].mean())])
    out=[mean,scale]
    for layer in (net[0],net[2],net[4]):
        out.extend([layer.weight.detach().numpy().T,layer.bias.detach().numpy()])
    out[-2]=out[-2]*np.asarray([500.,500.,100.])
    out[-1]=out[-1]*np.asarray([500.,500.,100.])
    return dict(network=[b.tolist() for b in out],fit_frames=len(x),fit_history=report)


def baseline(case,stage_detail=False):
    from .grip_adaptive import Adaptive
    from .grip_load_train import road
    from .grip_train import run

    class Recorder(Adaptive):
        def step(self,body,speed,edges,delta,axle,force):
            dv=0 if self.prev_speed is None else speed-self.prev_speed
            out=super().step(body,speed,edges,delta,axle,force)
            record.append([int(out is not delta),speed,dv,*self.support,sum(force[:2]),sum(force[2:]),
                           body[3],body[4],*axle,*delta,*out,self.uncertainty,self.adaptive_gain,
                           self.risk,self.boost,*(min((x for x,h in edges if x>t and .073<h<.125),default=1)
                                                  for t in [-.32,.03])])
            return out

    record=[]
    agent=Recorder()
    d=case['domain']
    r=run((d,case['command'],True,False),controller=lambda _:agent,road=road(d),index=case['index'],
          audit=True,stage_detail=stage_detail)
    r['interventions']=agent.interventions
    return r,np.asarray(record,float)


def collect(job):
    i,case,cache=job
    r,x=baseline(case)
    if r!=case['new']:
        raise ValueError(f'Unexpected 09c27a4 result for trajectory {i}')
    np.save(cache/f'{i}.npy',x)


# The training set is indexed only by the sampler. Policy inputs do not include IDs.
HARD=([513,469,562,540,499,471,556,497,587,561,534,481],[485,520,548])
GUARDS=([501,503,508,524,527,585],[470,475,479,480,482,483,487,498,500,502])


def init_worker(cache,net):
    global stream,starts,model,cases
    stream,starts,model,cases=cache,{},network(net),archive()


def checkpoint(i):
    """Replay the identical prefix once per worker, before the first possible action."""
    from .grip_wide import Wide,onset
    from .grip_train import Session,apply_domain,DT
    from .grip_load_train import road
    c=cases[i]
    d,cmd=c['domain'],c['command']
    a=np.load(stream/f'{i}.npy')
    x=a[:,[0,*range(1,24),25,27,28]]
    x[:,0]=cmd
    start=next(j for j,r in enumerate(x) if a[j,0] and onset(r))+d['delay']
    s=Session('stairs_80')
    apply_domain(s.p,d)
    s.grip=Wide((model,np.zeros((2,12))))
    surface=road(d)
    for j in range(start):
        if j>=d['delay']:
            s.command(dict(speed=cmd),j*DT)
        if surface:
            surface(s.p)
        s.step(j*DT)
    if s.grip.count:
        raise ValueError('Invalid training prefix')
    return s,start,cmd,d


def rollout(job):
    from copy import deepcopy
    from .grip_train import DT
    from .grip_load_train import road
    from .split_audit import SupportAudit
    i,weights=job
    if i not in starts:
        starts[i]=checkpoint(i)
    s,start,cmd,d=deepcopy(starts[i])
    s.grip.control=weights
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
    for j in range(start,start+212):
        s.command(dict(speed=cmd),j*DT)
        if surface:
            surface(p)
        s.step(j*DT)
        if j==start and not s.grip.fired:
            raise ValueError('Expected first intervention at checkpoint')
        peak=max(peak,abs(p.pitch()*57.29578))
        v=p.d.qvel[0]
        vmin=min(v,vmin)
        err+=(v-cmd)**2
        x=p.d.qpos[0]
        if peak>36 or v<-.65 or x>=3.35:
            break
    # Short training proxy only. Test trials start at the origin and retain all
    # four complete wheel-passage, contact, stability and distance checks.
    ok=x>=3.35 and peak<33
    phi=sum(map(sum,monitor.upward.values()))
    active=sum(min(t.peak_command_air)>=20 and None not in t.cross_ms for t in monitor.stairs)
    return round(float(28*ok+5*x+.5*vmin-peak*.15-5*np.sqrt(err/(j-start+1))-.048*phi+1.9*active),3)


def search(pool):
    from .grip_wide import LIMIT
    rng=np.random.default_rng(785621)
    means=np.zeros((2,12))
    means[:,[2,5]]=1.
    std=.40*LIMIT
    sd=np.array([std,std])
    retain=[[],[]]
    results=[]
    for it in range(10):
        for b,cluster in enumerate(HARD):
            pos=[cluster[(2*it+j)%len(cluster)] for j in range(3)]
            pos.append(GUARDS[b][it%len(GUARDS[b])])
            n=12
            batch=np.broadcast_to(means,(n,2,12)).copy()
            z=np.clip(rng.normal(means[b],sd[b],(n,12)),-LIMIT,LIMIT)
            z[0]=means[b]
            for k,a in enumerate(retain[b]):
                z[k+1]=a
            batch[:,b]=z
            scores=np.array(list(pool.map(rollout,[(i,a) for a in batch for i in pos]))).reshape(n,len(pos))
            vals=scores.mean(1)+.26*scores.min(1)
            elite=np.argsort(-vals)[:4]
            retain[b]=z[elite[:2]]
            means[b]=.22*means[b]+.78*z[elite].mean(0)
            sd[b]=np.maximum(.12*std,.4*sd[b]+.60*z[elite].std(0))
            results.append(dict(it=it,b=b,pos=pos,z=z.tolist(),scores=scores.tolist(),elite=elite.tolist()))
            print(it,b,pos,float(vals.max()),flush=True)
    return results


def screen(pool,stages,groups,late):
    """Reuse all recorded candidate scores, then progressively test on more surfaces."""
    hard=set(sum(HARD,[]))
    profiles=[]
    for b in (0,1):
        curves={}
        for stage in stages[9:] if late else stages[:9]:
            if stage['b']!=b or (late and stage['it']<5):
                continue
            for j,(z,scores) in enumerate(zip(stage['z'],stage['scores'])):
                if late:
                    if min(scores)<20 or j not in stage['elite'][:3]:
                        continue
                elif min(scores)<20 and j not in stage['elite'][:2]:
                    continue
                c=curves.setdefault(tuple(z),dict(key=[stage['it'],j],scores={}))
                c['scores'].update(dict(zip(stage['pos'],scores)))
        profiles.append(curves)
    screen_log=[]
    for round_id,n in enumerate([6,4,2] if late else [10,5,3,1]):
        jobs=[]
        for b,curves in enumerate(profiles):
            pos=groups[b]
            targets=[i for i in pos if i in hard]
            retain=[i for i in pos if i not in hard]
            if late:
                test=([562,499,513,540,587,469],[470,479,504,509,584])[b]
                sample=(test,targets+pos[:12],pos)[round_id]
            else:
                test=([562,513,499,540],[485,520,548,549])[b]
                sample=(test,targets+retain[:4],targets+retain[:15],pos)[round_id]
            for z,t in curves.items():
                jobs.extend((b,z,i) for i in sample if i not in t['scores'])
        jobs.sort(key=lambda j:j[2])
        rollouts=pool.map(rollout,[(i,np.asarray([z,z])) for _,z,i in jobs])
        for (b,z,i),value in zip(jobs,rollouts,strict=True):
            profiles[b][z]['scores'][i]=value
        for b,curves in enumerate(profiles):
            def rank(z):
                s=curves[z]['scores']
                return (sum(v<20 for v in s.values()),sum(v<20 and i in hard for i,v in s.items()),
                        -np.mean(list(s.values())))
            keys=sorted(curves,key=rank)
            # Copy the disjoint score table for inspection of rejected curves.
            screen_log.append(dict(stage=round_id,b=b,cases=[dict(z=list(z),**curves[z]) for z in keys]))
            profiles[b]={z:curves[z] for z in keys[:n]}
    return screen_log


def interpolate(pool,low,late,ids):
    """Search the two shoulders of the low-speed correction independently."""
    data=archive()
    a,b=late['z'],low['z']
    grid=[(q,width) for q in [.500,.515,.525] for width in [.012,.020,.030]]
    scores=[{} for _ in grid]
    jobs={}
    for k,(q,width) in enumerate(grid):
        for i in ids:
            cmd=data[i]['command']
            t=min(1.,max(0.,(.475-cmd)/width,(cmd-q)/width))
            if t in (0.,1.):
                scores[k][i]=(late if t==0 else low)['scores'][i]
            else:
                jobs.setdefault((i,t),[]).append(k)
    def controls(t):
        z=(1-t)*np.asarray(a)+t*np.asarray(b)
        return np.asarray([z,z])
    results=pool.map(rollout,[(i,controls(t)) for i,t in jobs])
    for ((i,_),indices),value in zip(jobs.items(),results,strict=True):
        for k in indices:
            scores[k][i]=value
    return dict(a=a,b=b,grid=grid,scores=scores)


def package(fit_log,stages,early,late,mix):
    cmd=[r['command'] for r in archive()]
    def quality(j,left):
        y=[v for i,v in mix['scores'][j].items() if (cmd[int(i)]<.475)==left]
        return sum(v<20 for v in y),-float(np.mean(y))
    a,b=[min(range(len(mix['grid'])),key=lambda i:quality(i,left)) for left in [True,False]]
    q,right=mix['grid'][b]
    left=mix['grid'][a][1]
    low,high=late[-2]['cases'][0],late[-1]['cases'][0]
    other=early[-2]['cases'][0]
    if (left,q,right)!=(.020,.525,.030):
        raise ValueError('Unexpected blend optimum, revalidate the continuous ramp before deployment')
    policy=dict(version=VERSION,network=fit_log['network'],control=[low['z'],high['z'],other['z']])
    report=dict(baseline='09c27a4',fit_seed=241908,cem_seed=785621,fit_frames=fit_log['fit_frames'],
                fit_history=fit_log['fit_history'],stages=stages,early=early,late=late,mix=mix,
                selected=[t['key'] for t in (low,high,other)],shoulders=[.475,left,q,right])
    return policy,report


def write(out,policy,report):
    for name,entry in [('policy',policy),('training',report)]:
        (out/(name+'.json')).write_text(json.dumps(entry,separators=(',',':'),allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    rows=archive()
    cache=args.out/'traces'
    cache.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(collect,[(i,c,cache) for i,c in enumerate(rows)]))
    fit_log=fit(rows,cache)
    groups=[[i for i,c in enumerate(rows) if scales(c['command'])[b]>0 and c['new']['active_ticks']]
            for b in range(2)]
    with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(cache,fit_log['network'])) as pool:
        stages=search(pool)
        early,late=[screen(pool,stages,groups,flag) for flag in (False,True)]
        mix=interpolate(pool,early[-2]['cases'][0],late[-2]['cases'][0],groups[0])
    write(args.out,*package(fit_log,stages,early,late,mix))


if __name__=='__main__':
    main()
