"""Offline counterfactual on the exact current encoder bus, not another rollout."""
import numpy as np
from .axis_sensor import encoders
from .axis_motor import servo
from .cedar_audit import reference
from .cedar_value import targets
from .kite_input import SCALE
from .step_env import SUBSTEPS,SERVO_STEPS

class Meter:
    def __init__(self,s,a,bank):
        self.counts=np.zeros((6,16),dtype=np.int64)
        self.active=self.ticks=self.i=0
        self.queued=None
        base=s.sensors.record
        update=a.update
        centres=np.asarray(bank['centres'])
        means=np.asarray(bank['means'])
        def record(*args):
            cmd=update(*args)
            self.new=None
            if a.stage=='gru':
                # Reuse the lateral stabilization on the actual packet. Replace
                # only the six GRU targets before FIFO clipping.
                z=means[int(np.argmin(((centres-a.h)**2).sum(1)))]
                change=(z-np.array(a.effects[-1][2:]))*SCALE
                d,l,turn=cmd
                d2=d+change
                l2=l.copy()
                for k in (0,1):l2[k*2:k*2+2,1:]+=change[3*k:3*k+2]
                self.new=(targets(cmd),targets((d2,l2,turn)))
            return cmd
        a.update=record
        def observe(p,cmd):
            base(p,cmd)
            pulse=self.i%(SUBSTEPS*SERVO_STEPS)
            self.i+=1
            if pulse%SUBSTEPS:return
            if pulse==0:
                self.applied=self.queued
                self.queued=self.new
                if self.queued is not None:
                    np.testing.assert_allclose(self.queued[0].ravel(),p.io.last_clipped*p.scale,rtol=0,atol=1e-9)
                if self.applied is not None:
                    x,y=self.applied
                    self.real=reference(x)
                    self.other=reference(y)
                    self.changed=(abs(x-y)>1e-6).ravel()
                    self.peak=np.zeros(16)
                    self.counts[0]+=self.changed
                    self.active+=1
            if self.applied is None:return
            bus=encoders(p.d.sensordata)
            actual=p.d.ctrl.copy()
            if np.max(abs(actual-servo(*self.real,bus,p.limits)))>1e-8:raise ValueError('encoder/servo mismatch')
            delta=np.abs(actual-servo(*self.other,bus,p.limits))
            self.peak=np.maximum(self.peak,delta)
            self.counts[1]+=np.abs(actual)>=p.limits-1e-9
            if pulse==0:self.counts[2]+=self.changed&(delta>1e-6)
            if pulse==(SERVO_STEPS-1)*SUBSTEPS:
                self.counts[3]+=self.changed&(self.peak>1e-6)
                self.counts[4]+=self.changed&(self.peak>=.01*p.limits)
                self.counts[5]+=self.changed&(self.peak>=.05*p.limits)
                self.ticks+=int(np.any(self.changed&(self.peak>=.05*p.limits)))
        s.sensors.record=observe

    def summary(self):
        return dict(active=self.active,materialTicks=self.ticks,counts=self.counts.tolist())
