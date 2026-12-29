"""OEM simulator only. No world, error, contact or forecast score reaches control."""
import json, math
import numpy as np
import mujoco as mj
from .axis_trial import (Rig as AxisRig,Sweep as AxisSweep,Score,Plant,START,boxes,model,apply_domain,
                         position as archived_position,control,BASE,reward)
from .axis_sensor import Estimator as OpenLoop
from .axis_vision import detect,_expose
from .axis_eval import read as archive
from .axis_policy import Axis
from .keel_sensor import Estimator
from .keel_policy import Keel

PARENT=dict(BASE,axis=archive('actor')['w'])


def position(spec,t):
    if len(spec)<6:return archived_position(spec,t)
    x,a,w,centre,b,kind=spec
    u=t-centre
    if kind=='chirp':
        return x+a*math.sin(w*u+.7*math.sin(b*u)+b)
    if kind=='pulse':
        return x+a*(1.9*math.exp(-.62*(w*u)**2)-1.)*math.cos(.5*b*u)
    raise ValueError(kind)


class DriftingIMU:
    """Measurement backend only. Perturb specified hardware channels before ADC."""
    def __init__(self,readout,bias,drift):
        self.readout=readout
        self.offset=np.asarray(bias)
        self.amplitude=np.asarray(drift)
        self.n=0

    def __call__(self,packet):
        a,g,q,dq=packet
        offset=self.offset+self.amplitude*math.sin(.8*(self.n*.002))
        self.n+=1
        return self.readout((a+offset[:3],g+offset[3:],q,dq))


class Rig(AxisRig):
    def __init__(self,row,raw=False):
        self.boxes=boxes(row)
        self.surfaces=row.get('surfaces',[])
        specs=row.get('motions',[])
        self.goal=(sum(specs[-1][:2]) if specs else row['sequence'][-1]['x'])+2.95
        start=[[position(s,0),0.,0.,0.] for s in specs]
        self.p=Plant(model(json.dumps([self.boxes,self.surfaces,start])))
        self.est=(OpenLoop if raw else Estimator)(seed=row.get('noise',1))
        if 'bias' in row:
            self.est.readout=DriftingIMU(self.est.readout,row['bias'],row['drift'])
        self.p.scale[3::4]=34.
        self.sensors=None
        for _ in range(START):
            self.advance(np.zeros(6),np.zeros((4,3)),0.)
        apply_domain(self.p,row['domain'])
        self.sensors=Score(self.p,self.boxes)

    def image(self):
        cam=self.p.d.body('d435')
        def read_depth(rays):
            return _expose(self.p,cam.xpos,cam.xmat.reshape(3,3),rays)
        if isinstance(self.est,Estimator):return self.est.observe(read_depth)
        return detect(read_depth,self.est.rot)


class Sweep(AxisSweep):
    def __init__(self,s,row,detail):
        super().__init__(s,row,detail)
        self.trajectory,self.spec=self.spec,[]
        self.first_rest=None

    def record(self,p,action):
        t=self.clock*.002
        for k,spec in enumerate(self.trajectory):
            x=float(p.d.geom_xpos[self.ids[k],0])
            self.rails[k]['x']=x
            if self.detail:assert abs(x-position(spec,t))<1.e-8
            p.d.mocap_pos[k,0]=position(spec,t+.002)
        super().record(p,action)
        if self.rest==200 and self.first_rest is None:self.first_rest=t+.002


def run(row,w,mode='keel',trace=None,detail=False):
    s=Rig(row,raw=mode=='inertial')
    p=s.p
    d=p.d
    if mode in ('flux','axis'):
        a=Axis(PARENT,row['speed'],mode)
    else:
        a=Keel(dict(PARENT,keel=w),row['speed'],mode)
    audit=Sweep(s,row,detail)
    forecasts=[]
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
        if detail and view and a.track and a.track[-1][0]==a.tick and not a.reason:
            # Diagnostic forecast compared to future displacement only in the
            # scorer. Relative coordinates remove arbitrary odometry origin.
            ref=audit.j
            trajectory=audit.trajectory
            now=d.geom_xpos[audit.ids[ref],0]
            samples=[]
            for dt in (.30,.56):
                future=position(trajectory[ref],i*.02+dt) if trajectory else now
                samples.append(float((a.motion(dt)-a.track[-1][1])-(future-now)))
            forecasts.append(samples)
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
    return dict(state=state,passed=success,fast=fast,end=dict(t=(i+1)*.02,x=x,y=y,joules=energy['batteryJ'],
                peakW=energy['peakW']),peak=audit.peak,recovery=audit.cost/max(1,audit.steps),
                contacts=audit.hits,actions=a.events,rails=logs,reason=a.reason,brake=brake,
                rmse=np.sqrt(np.mean(np.square(drift),axis=0)).tolist() if drift else None,
                forecastCount=len(forecasts),forecastMAE=np.mean(np.abs(forecasts),axis=0).tolist() if forecasts else None,
                fixes=getattr(s.est,'fixes',0),rolls=getattr(s.est,'rolls',0),
                alignment=float(sum(errors)/max(1,len(errors))))
