"""Identical plant and termination as Vault. All distances are offline metrics."""
import numpy as np
import math
import mujoco as mj
from .vault_trial import World,Sweep,frozen,control,read
from .lever_trial import baseline
from .vista_policy import Vista
from .vista_continuous import Continuous
from .prism_returns import BodyReturns


def compact(events):
    # The complete stream is available by deterministic replay. Keep regular
    # samples plus every gate/index transition and stage change.
    result=[]
    last=None
    for i,p in enumerate(events):
        key=(p['gate']>0,p['index'],p['stage'])
        if last!=key or i%8==0 or i==len(events)-1:
            result.append(dict(tick=p['tick'],stage=p['stage'],visible=p['visible'],
                index=p['index'],gate=round(p['gate'],6),lead=round(p['lead'],6),
                q=[round(v,6) for v in p['q']],u=[round(v,6) for v in p['u']],limited=p['limited']))
        last=key
    return result


def summarize(events):
    totals={}
    prev=None
    flips=active=0
    blocked=novel=0
    legs=[0,0,0,0]
    for p in events:
        g=p['gate']>0
        if prev is not None and g!=prev:flips+=1
        prev=g
        u=p['u']
        a=any(abs(v)>1e-6 for v in u)
        active+=a
        visible=p['visible']
        if visible:novel+=a
        blocked+=int(p['limited']>0)
        z=totals.setdefault(p['stage'],[0,0,0,0])
        z[0]+=1;z[1]+=not g;z[2]+=a;z[3]+=a and visible
        for i,j in enumerate((0,2,4)):
            legs[i]+=abs(u[j]-u[j+1])>1.e-5
        legs[3]+=abs(u[7])>1.e-5
    return dict(stages=totals,n=len(events),flips=flips,active=active,visibleActive=novel,limited=blocked,
                split=legs,slow=sum(p['index']==1 for p in events),
                leads=sum(p['lead']>1.e-6 and p['stage']=='cruise' and p['visible'] for p in events))


def run(row,w,mode='vista',trace=None,detail=True):
    if mode in ('pivot','lever','direct','constant','span','old_rule','cedar','prior_rule'):
        from .cedar_eval import simulate
        return simulate(row,'rule' if mode=='prior_rule' else mode,trace)
    s=World(row)
    p=s.p
    d=p.d
    net=baseline()
    actor=Continuous if 'free' in w else Vista
    a=actor(dict(net,cedar=w['motor'],vista=w),row['speed'],mode)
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
    effects=compact(a.effects) if mode=='vista' else []
    usage=summarize(a.effects)
    if mode!='vista':
        for item in plans:item.pop('pred',None)
        for event in a.events:
            for field in ('early','decision'):
                if field in event:event[field].pop('pred',None)
    return dict(rhythm=getattr(a,"rhythm",[]),choices=a.choices,stopTrace=a.stop_trace.copy() if mode=="vista" else [],usage=usage,effects=effects,plans=plans,bodyMin=meter.values,wheelMin=[g[:2] for g in meter.values],state=state,passed=success,fast=fast,end=dict(t=(i+1)*.02,x=x,y=y,joules=energy['batteryJ'],
                peakW=energy['peakW']),peak=audit.peak,recovery=audit.cost/max(1,audit.steps),
                contacts=audit.hits,actions=a.events,rails=logs,reason=a.reason,brake=brake,
                rmse=np.sqrt(np.mean(np.square(drift),axis=0)).tolist() if drift else None,
                fixes=getattr(s.est,'fixes',0),rolls=getattr(s.est,'rolls',0),
                alignment=float(sum(errors)/max(1,len(errors))))
