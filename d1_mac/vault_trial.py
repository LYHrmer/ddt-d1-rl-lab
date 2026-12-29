"""OEM rollouts, unchanged Keel stopping and acceptance. Outputs are score-only."""
from functools import lru_cache
import math
import numpy as np
import mujoco as mj
from .keel_trial import Rig,AxisSweep,control,PARENT,position as known,reward
from .keel_eval import read as archive
from .vault_policy import Vault,Keel
from .vault_value import read
from .vault_returns import WheelReturns


def position(spec,t):
    if len(spec)!=6 or spec[-1]!='beat':return known(spec,t)
    x,a,w,centre,b,_=spec
    u=t-centre
    return x+a*(.65*math.sin(w*u+b)+.35*math.sin(2.1*w*u-b))


class World(Rig):
    def __init__(self,row):
        # The model needs only initial coordinates. The environment advances
        # movers at 500 Hz; the driver has no access to these prescriptions.
        if any(len(s)==6 and s[-1]=='beat' for s in row.get('motions',[])):
            seed=dict(row,motions=[[position(s,0.),0.,0.,0.] for s in row['motions']])
            super().__init__(seed)
            self.goal=sum(row['motions'][-1][:2])+2.95
        else:super().__init__(row)


@lru_cache(maxsize=1)
def frozen():
    return dict(PARENT,keel=archive('actor')['w'],gap=read('gap'))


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


def run(row,w,mode='vault',trace=None,detail=False):
    s=World(row)
    p=s.p
    d=p.d
    a=Keel(frozen(),row['speed']) if mode=='keel' else Vault(dict(frozen(),vault=w),row['speed'],mode)
    audit=Sweep(s,row,detail)
    meter=WheelReturns(s)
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
    return dict(wheelMin=meter.values,state=state,passed=success,fast=fast,end=dict(t=(i+1)*.02,x=x,y=y,joules=energy['batteryJ'],
                peakW=energy['peakW']),peak=audit.peak,recovery=audit.cost/max(1,audit.steps),
                contacts=audit.hits,actions=a.events,rails=logs,reason=a.reason,brake=brake,
                rmse=np.sqrt(np.mean(np.square(drift),axis=0)).tolist() if drift else None,
                fixes=getattr(s.est,'fixes',0),rolls=getattr(s.est,'rolls',0),
                alignment=float(sum(errors)/max(1,len(errors))))
