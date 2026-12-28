"""Contact and true CoM are evaluation channels. They are not sent to the actor."""
import math
import numpy as np
import mujoco as mj
from .pulse_env import create,tick,Actor,initial,LiveMeter
from .pulse_course import courses
from .tack_trim import Trim


class Audit:
    def __init__(self,s,row,detail):
        self.rails=row['sequence']
        self.s=s
        self.long=0
        self.hits=[]
        self.j=0
        self.peak=0.
        self.z=0.
        self.lean=0.
        self.steps=0
        self.cost=0.
        self.detail=detail
        self.logs=[dict(air=0,speed=None,gap=.40,lift=0.,peak=0.,offset=0.) for _ in self.rails]
        self.ids=[s.p.m.geom(f'barrier_{i}').id for i in range(len(self.logs))]
        self.parts=[i for i in range(s.p.m.ngeom) if s.p.m.geom_bodyid[i] and
                    (s.p.m.geom_contype[i]&s.p.m.geom_conaffinity[self.ids[0]] or
                     s.p.m.geom_conaffinity[i]&s.p.m.geom_contype[self.ids[0]])]
        self.old=s.sensors.record
        s.sensors.record=self.record

    def hit(self,p):
        if self.hits:return
        for a,b in p.d.contact.geom:
            for bar,link in ((a,b),(b,a)):
                if bar in self.ids:
                    self.hits.append([self.ids.index(bar),p.m.body(p.m.geom_bodyid[link]).name])

    def record(self,p,action):
        self.old(p,action)
        d=p.d
        if self.s.sensors.collision:self.hit(p)
        x=float(d.qpos[0])
        if self.j+1<len(self.rails) and x>self.rails[self.j]['x']+1.55:
            self.j+=1
            self.long=0
        obj=self.rails[self.j]
        log=self.logs[self.j]
        dx=x-obj['x']
        if log['speed'] is None and dx>=0:
            log['speed']=float(d.qvel[0])
            log['lateral']=float(d.qpos[1]-obj['y'])
            log['over']=bool(abs(log['lateral'])+.30<obj['w']/2)
            log['airAtCentre']=not d.ncon
        self.long=0 if d.ncon or abs(dx)>1.05 else self.long+1
        log['air']=max(log['air'],self.long)
        tilt=math.acos(min(1.,max(-1.,float(d.xmat[p.b,8]))))
        self.peak=max(self.peak,tilt)
        log['peak']=max(log['peak'],tilt)
        if abs(dx)<.68:
            wheels=d.geom_xpos[p.w]
            low=float(min(wheels[:,2]))-.087
            log['lift']=max(log['lift'],low)
            offset=abs(d.subtree_com[p.b,0]-sum(wheels[:,0])*.25)
            log['offset']=max(log['offset'],float(offset))
            # True separation for the full evaluation. Cheap wheel distance in training.
            if self.detail:
                gap=min(mj.mj_geomDistance(p.m,d,k,self.ids[self.j],.40,None) for k in self.parts)
            else:
                gap=min(math.hypot(max(0,abs(xw-obj['x'])-obj['d']*.5),max(0,zw-obj['h']))-.087 for xw,_,zw in wheels)
            log['gap']=min(log['gap'],float(gap))
        elif .68<dx<1.5:
            self.cost+=tilt+.24*abs(float(d.qvel[2]))
            self.steps+=1


def run(row,w,mode='pulse',trace=None,detail=False):
    s=create(row)
    goal=row['speed']
    if isinstance(w,dict):
        from .pulse_balance import Balance
        actor=Balance(w,goal,mode)
    else:
        actor=Actor(w,goal,mode)
    stable=mode=='tack'
    if stable:s.sense=Trim()
    p=s.p
    s.sensors.energy=LiveMeter(p)
    audit=Audit(s,row,detail)
    hist=[]
    if trace:trace(s,actor,True)
    gate=0.
    last=0
    state='timeout'
    for i in range(1200*len(row['sequence'])+300):
        force=p.d.xfrc_applied[p.b]
        force[:]=0.
        for centre,fx,roll,pitch in row.get('impulses',[]):
            if abs(p.d.qpos[0]-centre)<.115:
                force[0],force[3],force[4]=fx,roll,pitch
        if stable:
            s.command(dict(speed=goal),i*.02)
            before=len(s.sense.events)
            if s.sense.stabilize and s.sense.bypass:s.actor.heading=0.
            s.step(i*.02)
            if len(s.sense.events)>before:s.sense.events[-1]['t']=i*.02
            issue=s.terminal or ('veto' if s.crossing and s.crossing.phase=='aborted' else None)
        else:
            actor.lateral=(s.sensors.travel[1],s.sensors.velocity[1])
            issue,v,view=tick(s,actor,20 if mode=='cap20' else 34)
            if actor.phase==0:
                hist.append(dict(t=i*.02,speed=v,dist=float(actor.centre-s.sensors.travel[0]+.02*v),
                                 relief=actor.relief))
        if trace:trace(s,actor,False)
        x,y=map(float,p.d.qpos[:2])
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
    fast=success and all(l['speed'] is not None and l['speed']>=1.8 and l['air']>100 and l['gap']>0. for l in logs)
    if detail and fast:
        fast=all(l['over'] and l['airAtCentre'] for l in logs)
    if stable:
        hist=[dict(t=e.get('t'),a=e['a']) for e in s.sense.events]
    return dict(state=state,passed=success,fast=fast,end=dict(t=(i+1)*.02,x=x,y=y,joules=energy['batteryJ'],
                peakW=energy['peakW']),peak=audit.peak,recovery=audit.cost/max(1,audit.steps),
                contacts=audit.hits,actions=hist,rails=logs)


def reward(row,r):
    n=len(r['rails'])
    progress=min(1.,r['end']['x']/(row['sequence'][-1]['x']+2.95))
    quality=0.
    for l in r['rails']:
        if l['speed'] is not None:
            quality+=min(1,l['air']/130)+min(1.,l['gap']/.045)+min(1.,l['speed']/2.1)-3*l['peak']-2*l['offset']
    return (5*progress+5*r['passed']+3*r['fast']+quality/n-4*r['recovery']-
            r['end']['joules']/(350*n)-r['end']['peakW']/7000-2*r['peak'])


def probe(row):
    r=run(row,initial(),detail=True)
    return row['name'],r['state'],r['fast'],round(reward(row,r),2),[(round(l['gap'],3),l['air'],round(l['speed'] or 0,2)) for l in r['rails']]


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(7) as pool:
        for q in pool.map(probe,courses('train',24)):print(*q,flush=True)
