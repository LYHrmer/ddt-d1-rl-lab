"""OEM simulation backend, independent sensor control and truth-only scoring."""
from functools import lru_cache
import json,math
import mujoco as mj
import numpy as np
from .step_env import Plant,assets,START,SERVO_STEPS,SUBSTEPS
from .pulse_course import ET,boxes,make_visual_model
from .pulse_trial import Audit,reward
from .p0_meter import LiveMeter,apply_domain
from .axis_policy import Axis
from .axis_sensor import install,Estimator,sample,encoders
from .axis_vision import observe
from .axis_motor import queue,servo
from .flux_eval import read as previous,prior

BASE=dict(prior('actor'),flow=previous('actor')['w'])


def position(spec,t):
    x,a,w,p,*extra=spec
    if extra:
        # A nonperiodic, smooth reversal is held out from training.
        return x+a*math.tanh(w*(t-p))*math.cos(extra[0]*t)
    return x+a*math.sin(w*t+p)


@lru_cache(maxsize=1)
def model(key):
    obs,surface,specs=json.loads(key)
    def terrain(doc):
        world=doc.find('worldbody')
        world.find("geom[@name='floor']").set('pos','0 0 -1')
        install(doc)
        ET.SubElement(world,'geom',name='ground_0',type='box',group='0',pos='12 0 -.07',size='16 4 .07')
        for i,b in enumerate(obs):
            parent=world
            where='{x} {y} {z}'.format(**b)
            if specs:
                parent=ET.SubElement(world,'body',name='sliding_'+str(i),mocap='true',
                                     pos=f"{position(specs[i],0)} {b['y']} {b['z']}")
                where='0 0 0'
            ET.SubElement(parent,'geom',name='barrier_'+str(i),type='box',group='0',pos=where,
                          size='{hx} {hy} {hz}'.format(**b))
        for i,p in enumerate(p for surface in surface for p in surface['parts']):
            ET.SubElement(world,'geom',name='terrain_'+str(i),type='box',group='0',
                          **{k:' '.join(map(str,v)) for k,v in p.items()})
    m=make_visual_model(d435=True,terrain=terrain)
    assert (m.geom_group==2).sum()>=36 and m.nsensordata==38
    return m


class Score:
    def __init__(self,p,obs):
        self.energy=LiveMeter(p)
        self.barriers={p.m.geom('barrier_'+str(i)).id for i in range(len(obs))}
        self.collision=False

    def check_contacts(self,p):
        self.collision |= any(i in self.barriers for i in p.d.contact.geom.ravel())

    def record(self,p,action):
        self.energy.record(p)
        self.check_contacts(p)


class Sweep(Audit):
    def __init__(self,s,row,detail):
        super().__init__(s,row,detail)
        self.spec=row.get('motions',[])
        self.rails=[dict(r) for r in self.rails]
        self.parts=[k for k in self.parts if s.p.m.body_rootid[s.p.m.geom_bodyid[k]]==s.p.b]
        assert self.parts and all(g in self.parts for g in s.p.w)
        self.clock=0
        self.braking=False
        self.margin=5.
        self.rest=0
        self.ix=np.asarray(self.parts)
        self.radii=s.p.m.geom_rbound[self.ix]
        self.half=s.p.m.geom_size[self.ids,0]

    def full_clearance(self,p):
        # Keep Audit’s original exact check inside 68 cm. Also check every
        # other pair throughout the rollout, culling only by bounding spheres
        # on the robot and by the x slab of the unrotated world box.
        d=p.d
        x=d.geom_xpos[self.ix,0]
        lo,hi=(x-self.radii).min(),(x+self.radii).max()
        for j,bar in enumerate(self.ids):
            centre=d.geom_xpos[bar,0]
            if j==self.j and abs(d.qpos[0]-centre)<.68:continue
            log=self.logs[j]
            bound=log['gap']+self.half[j]
            if centre<lo-bound or centre>hi+bound:continue
            for k in self.ix[abs(x-centre)<self.radii+bound]:
                log['gap']=min(log['gap'],float(mj.mj_geomDistance(p.m,d,k,bar,.4,None)))

    def record(self,p,action):
        t=self.clock*.002
        d=p.d
        for k,spec in enumerate(self.spec):
            x=float(d.geom_xpos[self.ids[k],0])
            self.rails[k]['x']=x
            if self.detail:assert abs(x-position(spec,t))<1.e-8
            d.mocap_pos[k,0]=position(spec,t+.002)
        super().record(p,action)
        if self.detail:self.full_clearance(p)
        if self.braking:
            self.margin=min(self.margin,min(mj.mj_geomDistance(p.m,d,i,self.ids[self.j],5.,None) for i in self.parts))
            stopped=(np.linalg.norm(d.qvel[:3])<.05 and np.linalg.norm(d.qvel[3:6])<.15
                     and d.xmat[p.b,8]>.99 and d.ncon>0 and np.max(abs(d.qvel[9:22:4]))<1.)
            self.rest=self.rest+1 if stopped else 0
        self.clock+=1


class Rig:
    name='nav_hub'

    def __init__(self,row):
        self.boxes=boxes(row)
        self.surfaces=row.get('surfaces',[])
        specs=row.get('motions',[])
        self.goal=(sum(specs[-1][:2]) if specs else row['sequence'][-1]['x'])+2.95
        self.p=Plant(model(json.dumps([self.boxes,self.surfaces,specs])))
        self.est=Estimator(seed=row.get('noise',1))
        self.p.scale[3::4]=34.
        self.sensors=None
        for _ in range(START):
            self.advance(np.zeros(6),np.zeros((4,3)),0.)
        apply_domain(self.p,row['domain'])
        self.sensors=Score(self.p,self.boxes)

    def snapshot(self):
        from .drive_server import poses
        d=self.p.d
        r=d.xmat[self.p.b]
        x,y,z=map(float,d.qpos[:3])
        return dict(t=round((self.p.tick-START)*.02,3),x=x,y=y,z=z,poses=poses(d.qpos[:23]),
                    pitch=math.degrees(math.asin(-r[6])),yaw=math.degrees(math.atan2(r[3],r[0])),
                    roll=math.degrees(math.atan2(r[7],r[8])),course=self.name,profile=[(-4.,0.),(28.,0.)],
                    width=8.,goal=self.goal,boxes=self.boxes,surfaces=self.surfaces)

    def advance(self,delta,legs,steer):
        p=self.p
        m,d=p.m,p.d
        action,q,dq=queue(p.io,p.scale,delta,legs,steer)
        p.last_legs=action.reshape(4,4)[:,:3]
        for _ in range(SERVO_STEPS):
            mj.mj_sensorPos(m,d)
            mj.mj_sensorVel(m,d)
            d.ctrl[:]=servo(q,dq,encoders(d.sensordata),p.limits)
            for _ in range(SUBSTEPS):
                mj.mj_step(m,d)
                self.est.push(sample(d.sensordata))
                if self.sensors:self.sensors.record(p,action)
        p.last=delta.copy()
        p.tick+=1
        mj.mj_forward(m,d)
        if not np.isfinite(d.qvel).all() or abs(d.time-p.tick*.02)>1.e-7:raise FloatingPointError
        if self.sensors:self.sensors.check_contacts(p)
        return bool(d.qpos[2]<.25 or d.xmat[p.b,8]<math.cos(.90) or assets.cpu_contacts(m,d)[1])


def control(actor,est,view):
    actor.lateral=(float(est.travel[1]),float(est.velocity[1]))
    return actor.update(view,float(est.travel[0]),est.speed,est.rot,est.gyro,est.q,est.rate)


def run(row,w,mode='axis',trace=None,detail=False):
    s=Rig(row)
    p=s.p
    d=p.d
    a=Axis(dict(BASE,axis=w),row['speed'],mode)
    audit=Sweep(s,row,detail)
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
        view=observe(p,s.est.rot) if i%3==0 and i not in mask and not a.veto else None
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
                     safe=state=='veto' and audit.margin>0.,duration=a.braking*.02)
    energy=s.sensors.energy.snapshot()
    success=state=='finish'
    fast=success and all(l['speed'] is not None and l['speed']>=1.8 and l['air']>100 and l['gap']>0.
                         and l['over'] and l['airAtCentre'] for l in logs)
    return dict(state=state,passed=success,fast=fast,end=dict(t=(i+1)*.02,x=x,y=y,joules=energy['batteryJ'],
                peakW=energy['peakW']),peak=audit.peak,recovery=audit.cost/max(1,audit.steps),
                contacts=audit.hits,actions=a.events,rails=logs,reason=a.reason,brake=brake,
                rmse=np.sqrt(np.mean(np.square(drift),axis=0)).tolist() if drift else None,
                alignment=float(sum(errors)/max(1,len(errors))))
