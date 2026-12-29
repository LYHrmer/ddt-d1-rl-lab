"""Shared OEM physical rollouts. Only observations from the sensor packet go to the actor."""
from functools import lru_cache
import json,math
import numpy as np
from .pulse_env import Session,apply_domain,LiveMeter,jump_vision
from .pulse_course import ET,boxes,Course,make_visual_model,build
from .pulse_trial import Audit,reward
from .pulse_balance import Balance
from .pulse_eval import read as prior
from .flux_policy import Flux,init


def position(spec,t):
    x,a,w,p=spec
    return x+a*math.sin(w*t+p)


@lru_cache(maxsize=1)
def moving_model(key):
    obs,surface,specs=json.loads(key)
    def terrain(doc):
        world=doc.find('worldbody')
        world.find("geom[@name='floor']").set('pos','0 0 -1')
        ET.SubElement(ET.SubElement(doc,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
        ET.SubElement(world,'geom',name='ground_0',type='box',group='0',pos='12 0 -.07',size='16 4 .07')
        for i,(b,spec) in enumerate(zip(obs,specs,strict=True)):
            body=ET.SubElement(world,'body',name='sliding_'+str(i),mocap='true',pos=f"{position(spec,0)} {b['y']} {b['z']}")
            ET.SubElement(body,'geom',name='barrier_'+str(i),type='box',group='0',size='{hx} {hy} {hz}'.format(**b))
        for i,p in enumerate(p for surface in surface for p in surface['parts']):
            ET.SubElement(world,'geom',name='terrain_'+str(i),type='box',group='0',
                          **{k:' '.join(map(str,v)) for k,v in p.items()})
    m=make_visual_model(d435=True,terrain=terrain)
    assert (m.geom_group==2).sum()>=36
    return m


def create(row):
    if row.get('motions'):
        obs=boxes(row)
        surface=row.get('surfaces',[])
        key=json.dumps([obs,surface,row['motions']])
        world=Course(moving_model(key),[(-4.,0.),(28.,0.)],[],True)
        world.width=8.
        world.boxes=obs
        world.surfaces=surface
        world.goal=sum(row['motions'][-1][:2])+2.95
    else:
        world=build(row)
    s=Session('nav_hub',world=world,stair_policy='orbit')
    apply_domain(s.p,row['domain'])
    return s


class Sweep(Audit):
    def __init__(self,s,row,detail):
        super().__init__(s,row,detail)
        self.spec=row['motions']
        self.rails=[dict(r) for r in self.rails]
        self.parts=[k for k in self.parts if s.p.m.body_rootid[s.p.m.geom_bodyid[k]]==s.p.b]
        assert self.parts and all(g in self.parts for g in s.p.w)
        self.clock=0

    def record(self,p,action):
        t=self.clock*.002
        for k,spec in enumerate(self.spec):
            x=float(p.d.geom_xpos[self.ids[k],0])
            self.rails[k]['x']=x
            if self.detail:assert abs(x-position(spec,t))<1.e-8
            p.d.mocap_pos[k,0]=position(spec,t+.002)
        super().record(p,action)
        self.clock+=1


def tick(s,a,mask):
    p=s.p
    p.scale[3::4]=34
    bus=s.sensors
    rot=p.d.xmat[p.b]
    v=bus.forward_speed(rot.reshape(3,3))
    cam=(a.start is None or isinstance(a,Flux)) and a.tick%3==0 and a.tick not in mask
    view=jump_vision(p,transverse=True) if cam else None
    a.lateral=(bus.travel[1],bus.velocity[1])
    delta,legs,steer=a.update(view,float(bus.travel[0]),v,rot,p.d.qvel[3:6],p.d.qpos[7:23],p.d.qvel[6:22])
    fallen=p.advance(0.,delta,bus,steer=steer,leg_offsets=legs)
    bus.check_contacts(p)
    return ('collision' if bus.collision else 'fallen' if fallen else 'veto' if a.veto else None),v


BASE=prior('actor')


def run(row,w,mode='flux',trace=None,detail=False):
    s=create(row)
    goal=row['speed']
    old=mode=='pulse'
    actor=Balance(BASE,goal,mode) if old else Flux(dict(BASE,flow=w),goal,mode)
    p=s.p
    s.sensors.energy=LiveMeter(p)
    audit=(Sweep if row.get('motions') else Audit)(s,row,detail)
    hist=[] if old else actor.events
    if trace:trace(s,actor,True)
    gate=0.
    last=0
    state='timeout'
    mask=set(row.get('miss',[]))
    errors=[]
    for i in range(1200*len(row['sequence'])+300):
        force=p.d.xfrc_applied[p.b]
        force[:]=0.
        for centre,fx,roll,pitch in row.get('impulses',[]):
            if abs(p.d.qpos[0]-centre)<.115:
                force[0],force[3],force[4]=fx,roll,pitch
        issue,v=tick(s,actor,mask)
        if old and actor.phase==0:
            hist.append(dict(t=i*.02,speed=v,dist=float(actor.centre-s.sensors.travel[0]+.02*v),relief=actor.relief))
        if trace:trace(s,actor,False)
        x,y=map(float,p.d.qpos[:2])
        if actor.start is None and i>60:errors.append(abs(p.d.xmat[p.b,3])+abs(y)*.4)
        if issue:
            state=issue
            if issue=='collision':audit.hit(p)
            break
        if x>gate+.055:
            gate=x
            last=i
        if i-last>=125:
            state='stall'
            break
        if abs(y)>2.3:
            state='lateral'
            break
        if x>=s.world.goal:
            state='finish' if abs(y)<.29 else 'offset'
            break
    logs=audit.logs
    energy=s.sensors.energy.snapshot()
    success=state=='finish'
    fast=success and all(l['speed'] is not None and l['speed']>=1.8 and l['air']>100 and l['gap']>0.
                         and l['over'] and l['airAtCentre'] for l in logs)
    return dict(state=state,passed=success,fast=fast,end=dict(t=(i+1)*.02,x=x,y=y,joules=energy['batteryJ'],
                peakW=energy['peakW']),peak=audit.peak,recovery=audit.cost/max(1,audit.steps),
                contacts=audit.hits,actions=hist,rails=logs,reason=getattr(actor,'reason',None),
                alignment=float(sum(errors)/max(1,len(errors))))


def demo():
    from .flux_build import DEMO
    return dict(name='demo',speed=2.1,domain={},sequence=[dict(x=x,y=0.,w=1.6,d=.04,h=h,block=0.)
                for x,a,w,p,h in DEMO],motions=[list(v[:4]) for v in DEMO])
