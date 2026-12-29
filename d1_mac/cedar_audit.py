"""Offline actuation metrology. No results are returned to the actor."""
import numpy as np
from .axis_sensor import encoders
from .axis_motor import servo
from .step_env import Q0,SERVO_STEPS,SUBSTEPS
from .cedar_value import GAIN,RANGE,SIGN


def reference(t):
    value=t.reshape(-1)
    q=Q0+value
    q[3::4]=0.
    speed=np.zeros(16)
    speed[3::4]=value[3::4]
    return q,speed


class Actuation:
    def __init__(self,s,actor,mode):
        self.mode=mode
        self.frames=0
        self.stats=np.zeros((11,16),np.int64)
        self.peaks=np.zeros(16)
        self.neutral_error=np.zeros(16)
        self.previous=None
        old=s.sensors.record
        self.enabled=True
        self.i=0

        def observe(p,cmd):
            old(p,cmd)
            if not self.enabled:return
            j=self.i%(SERVO_STEPS*SUBSTEPS)
            self.i+=1
            if j%SUBSTEPS:return
            k=j//SUBSTEPS
            # At this offset the detached encoder readings in the measurement
            # bus still correspond to the current servo pulse. Check identity.
            bus=encoders(p.d.sensordata)
            if k==0:
                e=actor.effects[-1]
                if e['tick']!=self.frames+1:raise ValueError('actuator clock')
                issued=np.array(e['issued'])
                base=np.array(e['base'])
                neutral=np.array(e['neutral'])
                if np.max(abs(issued.ravel()-p.io.last_clipped*p.scale))>1e-9:raise ValueError('queued target')
                applied=(abs(issued-base)>1.e-6)
                r=np.array(e['raw'])
                request=np.zeros((4,4))
                request[:,1]=np.repeat(r[:2],2)
                request[:,2]=np.repeat(r[2:4],2)+SIGN*r[7]
                request[:,3]=np.repeat(r[4:6],2)+SIGN*r[6]
                attempt=abs(request)>1.e-6
                headroom=abs(issued-neutral)<=RANGE+1e-9
                if mode=='cedar' and not np.all(headroom|~applied):raise ValueError('unavailable action')
                self.stats[0]+=attempt.ravel()
                self.stats[1]+=(attempt&~applied).ravel()
                self.stats[2]+=applied.ravel()
                self.stats[3]+=(applied&~headroom).ravel()
                self.stats[4]+=(abs(base-neutral)>RANGE+1.e-9).ravel()
                if self.previous is not None:
                    last,initial,n=self.previous
                    self.current=reference(last)
                    self.original=reference(initial)
                    self.changed=(abs(last-initial)>1.e-6).ravel()
                    self.stats[5]+=self.changed
                    self.did=np.zeros(16,dtype=bool)
                    self.widest=np.zeros(16)
                    q,v=bus
                    point=q-Q0+12./450.*v
                    point[3::4]=v[3::4]
                    self.neutral_error+=abs(point-n.ravel())*np.tile(GAIN,4)
                self.previous=issued,base,neutral
            actual=p.d.ctrl.copy()
            if np.any(abs(actual)>p.limits+1e-9):raise ValueError('unsafe delivered drive')
            self.peaks=np.maximum(self.peaks,abs(actual))
            self.stats[8]+=abs(actual)>p.limits-1.e-9
            if self.frames:
                calc=servo(*self.current,bus,p.limits)
                if np.max(abs(calc-actual))>1.e-8:raise ValueError('PD replay')
                delta=abs(actual-servo(*self.original,bus,p.limits))
                self.widest=np.maximum(self.widest,delta)
                diff=delta>1.e-6
                if k==0:self.stats[6]+=diff&self.changed
                self.did|=diff&self.changed
                if k==SERVO_STEPS-1:
                    self.stats[7]+=self.did
                    self.stats[9]+=self.changed&(self.widest>=.01*p.limits)
                    self.stats[10]+=self.changed&(self.widest>=.05*p.limits)
            if k==SERVO_STEPS-1:self.frames+=1

        s.sensors.record=observe

    def summary(self,events):
        self.enabled=False
        if len(events)!=self.frames:raise ValueError('lost command')
        gate=np.array([e['gate']>0. for e in events])
        flips=np.where(gate[1:]!=gate[:-1])[0]+1
        stable=[j for j in flips if events[j-1]['stage']==events[j]['stage']!='brake']
        visible=[j for j in stable if events[j]['visible'] and events[j-1]['visible']]
        changes=sum(e['index']==1 and e['visible'] for e in events)
        scores=[e['q'][1] for e in events if e['visible'] and e['stage']!='brake']
        return dict(n=self.frames,stats=self.stats.tolist(),peak=self.peaks.tolist(),
            err=self.neutral_error.tolist(),sameStage=len(stable),sameVisible=len(visible),
            active=int(sum(gate)),flips=len(flips),slow=changes,scoreRange=[min(scores),max(scores)] if scores else [])


class ContactClock:
    """Track physical takeoff separately from the decision to preload."""
    def __init__(self,s):
        record=s.sensors.record
        self.step=0
        self.free=0
        self.spans=[]

        def observe(plant,cmd):
            record(plant,cmd)
            self.free=0 if plant.d.ncon else self.free+1
            if self.free==101:
                self.spans.append([self.step-100,101])
            elif self.free>101:self.spans[-1][1]=self.free
            self.step+=1
        s.sensors.record=observe

    def summary(self,actions):
        # First qualifying continuous no-contact interval beginning after
        # trigger and before the following trigger, capped at one second.
        at=[round(v['t']*500) for v in actions]
        stops=at[1:]+[self.step]
        return [next((v for v in self.spans if k<=v[0]<min(t,k+500)),None) for k,t in zip(at,stops)]
