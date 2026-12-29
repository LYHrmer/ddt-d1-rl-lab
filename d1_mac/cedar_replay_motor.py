"""Observe the OEM queue and actual torque command after the controller returns.

All taps run on the instrumentation side, separate from the policy. Targets
are relative joint angles and wheel rates. A clipped target becomes the PD
reference one policy tick later. Reaching a torque limit is distinct from
clipping a joint target. Use archived encoder velocities for the wheel check.
"""
from hashlib import sha256
import numpy as np

from .axis_sensor import encoders
from .axis_motor import servo
from .step_env import Q0, SERVO_STEPS, SUBSTEPS

ORDER=[f'{leg}_{axis}' for leg in ('FL','FR','RL','RR')
       for axis in ('hip','thigh','knee','wheel')]


class ServoLog:
    """Record all queued commands plus the five PD intervals they precede."""
    def __init__(self,rig,actor=None):
        p=rig.p
        self.scale=p.scale.copy()
        self.limits=p.limits.copy()
        self.warmup=p.io.last_clipped*self.scale
        self.last=self.warmup
        self.clipped=np.zeros(16,dtype=np.int64)
        self.saturation=self.clipped.copy()
        self.maxima=np.zeros(16)
        self.pending=None
        self.digest=sha256()
        self.n=0
        self.steps=[]
        self.contact=[]
        self.baseline=None
        self.adjusted=self.clipped.copy()
        self.changed=self.clipped.copy()
        self.intended=self.clipped.copy()
        self.trimmed=self.clipped.copy()
        record,advance=rig.sensors.record,rig.advance

        def observe(plant,action):
            record(plant,action)
            self.steps.append(plant.d.ctrl.copy())
            self.contact.append(bool(plant.d.ncon))

        def drive(delta,legs,yaw):
            if self.pending is not None or self.steps:raise ValueError('Unread drive sample')
            raw=np.empty((4,4))
            raw[:,:3]=legs
            raw[:,3]=np.repeat(delta[2::3],2)+np.array([-yaw,yaw,-yaw,yaw])
            raw=raw.ravel()
            # Predict only the first servo sample, for which we have the
            # corresponding encoder bus at the boundary. Do not call mj_step.
            active=p.io.last_clipped*p.scale
            if not np.array_equal(active,self.last):raise ValueError('FIFO clock mismatch')
            target,rate=Q0+active,np.zeros(16)
            target[3::4]=Q0[3::4]
            rate[3::4]=active[3::4]
            enc=encoders(p.d.sensordata)
            expected=servo(target,rate,enc,p.limits)
            # Compare the first actual impulse to the reference target from
            # the *same* tick. Keep the encoder snapshot and gate history
            # fixed. This local calculation does not simulate a different run.
            shift=None
            if self.baseline is not None:
                ref=Q0+self.baseline
                ref[3::4]=Q0[3::4]
                rates=np.zeros(16)
                rates[3::4]=self.baseline[3::4]
                shift=expected-servo(ref,rates,enc,p.limits)
                revised=abs(self.baseline-active)>1.e-6
                self.adjusted+=revised
                self.changed+=revised & (abs(shift)>1.e-6)
            done=advance(delta,legs,yaw)
            cmd=p.io.last_clipped*p.scale
            if np.max(abs(cmd-np.clip(raw,-p.scale,p.scale)))>1e-11:
                raise ValueError('Queued target differs from OEM limiter')
            if np.max(abs(active.reshape(4,4)[:,:3]-p.last_legs))>1e-11:
                raise ValueError('Leg target bypassed the FIFO')
            pulses=np.asarray(self.steps)
            if pulses.shape!=(SERVO_STEPS*SUBSTEPS,16) or not np.isfinite(pulses).all():
                raise ValueError('Servo input clock mismatch')
            if np.max(abs(pulses[0]-expected))>1e-9:
                raise ValueError(f'FIFO torque mismatch at {self.n}, {np.max(abs(pulses[0]-expected))}')
            pulses=pulses.reshape(SERVO_STEPS,SUBSTEPS,16)
            if np.any(pulses!=pulses[:,:1]):raise ValueError('Torque changed within servo interval')
            tau=pulses[:,0]
            peak=abs(tau).max(0)
            if (peak>p.limits+1e-12).any():raise ValueError('Exceeded torque limit')
            cap=(abs(raw-cmd)>1e-9)
            sat=(abs(tau)>p.limits-1e-9).sum(0)
            self.digest.update(np.vstack([raw,cmd,active,tau]).astype('<f8').tobytes())
            self.maxima=np.maximum(self.maxima,peak)
            self.saturation+=sat
            self.clipped+=cap
            # Store only over-limit requests as sparse overrides to the
            # command, and recover active target from the preceding frame.
            self.pending=dict(target=cmd.round(7).tolist(),peak=peak.round(6).tolist(),
                              cap=[[int(i),float(raw[i])] for i in np.flatnonzero(cap)],
                              saturation=[[int(i),int(sat[i])] for i in np.flatnonzero(sat)])
            if actor is not None:
                event=actor.effects[-1]
                if event['tick']!=self.n+1:raise ValueError('Actuator clock mismatch')
                logged=np.asarray(event['issued']).ravel()
                self.baseline=base=np.asarray(event['base']).ravel()
                if np.max(abs(logged-cmd))>1.e-11 or (abs(base)>self.scale+1.e-11).any():
                    raise ValueError('Policy and drive disagree')
                self.pending['base']=base.round(7).tolist()
                if shift is not None:self.pending['delta']=shift.round(6).tolist()
                # Expand pre-projection intent in the same order as the motors.
                u=np.asarray(event['raw'])
                intent=np.zeros((4,4))
                intent[:,1]=np.repeat(u[:2],2)
                signs=np.array([-1.,1.,-1.,1.])
                intent[:,2]=np.repeat(u[2:4],2)+signs*u[7]
                intent[:,3]=np.repeat(u[4:6],2)+signs*u[6]
                issued=abs(intent.ravel())>1.e-6
                self.intended+=issued
                self.trimmed+=issued & (abs(cmd-base)<=1.e-6)
            self.last=cmd
            self.n+=1
            self.steps.clear()
            return done

        rig.sensors.record=observe
        rig.advance=drive

    def sample(self,frame):
        if self.pending is None or round(frame['t']*50)!=self.n-1:
            raise ValueError('Servo and visual clock drift')
        frame['servo']=self.pending
        self.pending=None

    def flight(self,actions):
        """Find each sustained all-contact-free span in the native 2 ms trace."""
        changes=np.diff(np.asarray([True,*self.contact,True],dtype=int))
        spans=[[int(i),int(j-i)] for i,j in zip(np.flatnonzero(changes<0),np.flatnonzero(changes>0),strict=True)
               if j-i>100]
        starts=[round(e['t']*500) for e in actions]
        ends=starts[1:]+[len(self.contact)]
        return [next((span for span in spans if start<=span[0]<min(start+500,end)),None)
                for start,end in zip(starts,ends)]

    def finish(self,frames):
        if self.pending is not None or self.n!=len(frames)-1:raise ValueError('Incomplete servo record')
        if not all('servo' in f for f in frames[:-1]):raise ValueError('Missing servo target')
        return dict(requested=self.intended.tolist(),zeroed=self.trimmed.tolist(),
                    adjusted=self.adjusted.tolist(),changed=self.changed.tolist(),
                    initial=self.warmup.tolist(),scale=self.scale.tolist(),limit=self.limits.tolist(),
                    reference=Q0.tolist(),issued=self.n,pulses=SERVO_STEPS*self.n,
                    saturated=self.saturation.tolist(),clipped=self.clipped.tolist(),
                    peak=self.maxima.tolist(),sha256=self.digest.hexdigest())
