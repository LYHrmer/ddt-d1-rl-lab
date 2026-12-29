"""Identical plant and termination as Vault. All distances are offline metrics."""
import numpy as np
import math
import mujoco as mj
from .vault_trial import World,Sweep,frozen,control,read
from .lever_policy import Lever
from .span_trial import run as original
from .span_data import read as span_read

from .prism_data import read as prior
from functools import lru_cache


@lru_cache(maxsize=1)
def baseline():
    return dict(frozen(),vault=read('actor')['w'],prism=prior('actor'),span=span_read('actor'))

from .prism_returns import BodyReturns


def run(row,w,mode='lever',trace=None,detail=True):
    if mode in ('span','old_rule','prism'):
        legacy='rule' if mode=='old_rule' else mode
        return original(row,w,legacy,trace,detail)
    s=World(row)
    p=s.p
    d=p.d
    net=baseline()
    a=Lever(dict(net,lever=w),row['speed'],mode)
    audit=Sweep(s,row,detail)
    meter=BodyReturns(s)
    if trace:trace(s,a,True)
    gate=last=0
    state='timeout'
    mask=set(row.get('miss',[]))
    errors=[]
    brake=None
    drift=[]
    for i in range(1200*len(row['sequence'])+300):
        force=d.xfrc_applied[p.b]
        force[:]=0.
        for centre,fx,roll,pitch in row.get('impulses',[]):
            if abs(d.qpos[0]-centre)<.115:
                force[0],force[3],force[4]=fx,roll,pitch
        view=s.image() if i%3==0 and i not in mask and not a.veto else None
        cmd=control(a,s.est,view)
        if a.veto and not brake:
            brake=dict(t=i*.02,x=float(d.qpos[0]),speed=float(d.qvel[0]),cause=a.reason)
            audit.braking=True
        fallen=s.advance(*cmd)
        if trace:trace(s,a,False)
        x,y=map(float,d.qpos[:2])
        if detail:
            drift.append([s.est.travel[0]-x,s.est.travel[1]-y,s.est.velocity[0]-d.qvel[0],
                          np.linalg.norm(s.est.rot-d.xmat[p.b])/math.sqrt(2)])
        if a.start is None and i>60:errors.append(abs(d.xmat[p.b,3])+abs(y)*.4)
        if s.sensors.collision:
            state='collision'
            audit.hit(p)
            break
        if fallen:
            state='fallen'
            break
        if brake:
            if detail:
                audit.margin=min(audit.margin,min(mj.mj_geomDistance(p.m,d,k,audit.ids[audit.j],5.,None)
                                                  for k in audit.parts))
            if a.braking>=100:
                state='veto' if audit.rest>=200 else 'unstopped'
                break
            continue
        if x>gate+.055:
            gate=x
            last=i
        if i-last>=125:
            state='stall'
            break
        if abs(y)>2.3:
            state='lateral'
            break
        if x>=s.goal:
            state='finish' if abs(y)<.29 else 'offset'
            break
    logs=audit.logs
    if brake:
        brake.update(distance=x-brake['x'],margin=audit.margin,rest=audit.rest*.002,
                     firstRest=audit.first_rest,bound=getattr(a,'bound',None),closing=getattr(a,'closing',None),
                     safe=state=='veto' and audit.margin>0.,duration=a.braking*.02)
    energy=s.sensors.energy.snapshot()
    success=state=='finish'
    fast=success and all(l['speed'] is not None and l['speed']>=1.8 and l['air']>100 and l['gap']>0.
                         and l['over'] and l['airAtCentre'] for l in logs)
    plans=[{k:v for k,v in z.items() if k not in ('path','x')} for z in getattr(a,'plans',[])]
    effects=[{k:v for k,v in z.items() if k!='x'} for z in a.effects]
    if mode!='lever':
        for item in plans+effects:item.pop('pred',None)
        for event in a.events:
            for field in ('early','decision'):
                if field in event:event[field].pop('pred',None)
    return dict(effects=effects,plans=plans,bodyMin=meter.values,wheelMin=[g[:2] for g in meter.values],state=state,passed=success,fast=fast,end=dict(t=(i+1)*.02,x=x,y=y,joules=energy['batteryJ'],
                peakW=energy['peakW']),peak=audit.peak,recovery=audit.cost/max(1,audit.steps),
                contacts=audit.hits,actions=a.events,rails=logs,reason=a.reason,brake=brake,
                rmse=np.sqrt(np.mean(np.square(drift),axis=0)).tolist() if drift else None,
                fixes=getattr(s.est,'fixes',0),rolls=getattr(s.est,'rolls',0),
                alignment=float(sum(errors)/max(1,len(errors))))
