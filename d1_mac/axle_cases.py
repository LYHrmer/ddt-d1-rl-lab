"""Paired D1 braking tests, including first-hand axle saturation measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import json
import numpy as np
from .grip_reserve import Reserve
from .reserve_cases import fresh
from .grip_train import run
from .grip_load_train import road
from .train_coord import ramp

ROOT=Path(__file__).parent/'results/stair_traction'
SEED=940127

def history():
    for name in ('archive','blind'):
        rows=json.loads((ROOT.parent/'stair_reserve'/(name+'.json')).read_text())['rows']
        for c in rows:
            yield dict(**{k:v for k,v in c.items() if k not in ('previous','current')},
                       previous=c['current'])

def independent():
    for c in fresh(SEED):
        yield dict(c,batch='independent')

def measure(c,controller,*,force_audit=None,**kwargs):
    stream=[]
    class Meter(controller):
        def step(self,body,speed,edges,delta,axle,force):
            out=super().step(body,speed,edges,delta,axle,force)
            if self.braking>=.01 and self.coord_gain>0:
                f,r=sum(force[:2]),sum(force[2:])
                stream.append((f/(f+r) if f+r>=50. else None,out[2],out[5]))
            return out
    agent=Meter(**kwargs)
    d=c['domain']
    data=run((d,c['start'],True,False),controller=lambda _:agent,schedule=partial(ramp,c),
             road=road(d),audit=True,stage_detail=True,tracking_detail=True,force_audit=force_audit)
    diff=[abs(a[0]-b[0]) for a,b in zip(stream,stream[1:]) if a[0] is not None and b[0] is not None]
    data.update(load_tv=float(sum(diff)),load_transitions=len(diff),load_jump=float(np.mean(diff)) if diff else 0.,
                frames=len(stream),wheel_cap_ms=20*sum(int(max(f,r)>=4.99) for _,f,r in stream),
                drive_gap=float(np.mean([5.-max(f,r) for _,f,r in stream])) if stream else 0.)
    for name,k in [('front',1),('rear',2)]:
        for tag,threshold in [('cap',4.99),('near',4.5)]:
            data[f'{name}_{tag}_ms']=20*sum(int(s[k]>=threshold) for s in stream)
        data[name+'_abs_ms']=20*sum(int(abs(s[k])>=4.99) for s in stream)
    return data,agent

def previous(c):
    data,_=measure(c,Reserve)
    for k,v in c.get('previous',{}).items():
        if data[k]!=v:raise ValueError((c['batch'],c['group'],c['index'],k,v,data[k]))
    return dict(c,previous=data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for name,cases in [('archive',history()),('blind',independent())]:
            out=[]
            for row in pool.map(previous,cases):
                out.append(row)
                if len(out)%48==0:print(name,len(out),flush=True)
            (args.work/(name+'-previous.json')).write_text(json.dumps(out,allow_nan=False))
