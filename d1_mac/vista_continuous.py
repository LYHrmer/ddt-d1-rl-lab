"""Experimental ungated, recurrent 50 Hz policy. Only the motor reference and safety stack remain."""
import math
import numpy as np
from .vista_policy import Vista
from .span_policy import Span
from .cedar_value import weights


class Continuous(Vista):
    def __init__(self,net,goal,mode='vista'):
        super().__init__(net,goal,mode)
        self.free=self.vista['free']
        self.model_c=weights(self.free)
        self.mode_c='open'
        self.action=np.zeros(15)
        self.collect=self.accept
        self.record=None
        self.rhythm=[]

    def inputs_c(self,z,v,r,g,q,dq,neutral):
        # Keep encoder and feasible-command features. Remove Cedar's hard-coded
        # size flags, brake distance, bad-frame counts and previous scalar gate.
        x=super().inputs_c(z,v,r,g,q,dq,neutral)
        x[29:34]=0.
        x[35]=0.
        if self.features is not None:
            f=self.features
            if self.arm!='no_space':
                x[29:33]=[f[12]-1.,4*f[13],f[15],f[16]]
            if self.arm!='no_reach':x[33]=f[18]
            x[35]=float(f[8])
        if self.arm=='snapshot':x[[24,28]]=0.
        if self.arm=='no_memory':self.latent.fill(0.)
        return np.clip(x,-1.5,1.5)

    def accept(self,x,y):
        if self.record is not None:self.record(x.copy(),y.copy())
        # The stop choice comes from the separate spatial critic. Positive
        # speed reductions remain reversible until a real veto is issued.
        y[12]=0.
        if self.arm=='no_brake':y[11]=0.
        if self.arm=='no_timing':y[:3]=0.
        if self.arm=='no_cadence':y[0]=0.
        if self.arm=='no_motor':y[3:11]=0.
        if self.arm=='tied':
            for j in (3,5,7):y[j:j+2]=float(y[j:j+2].mean())
        self.action=y.copy()

    def horizon(self,v):
        # Evaluate on every verified packet until the existing last-safe
        # trigger. No two-tick permission window or fixed initiation offset.
        ref=Span.horizon(self,v)
        if self.features is None or not self.verified or self.reason:return ref
        dx=self.motion(0)-self.position
        trigger=max(1.08,v*ref+.008*self.g[2])
        spare=dx-trigger
        future=self.motion(.02)-self.position-.02*v-trigger
        if (spare>0. and future>=-.045 and abs(v-self.goal)<=.105 and
                self.packet[3]>=.997 and abs(self.features[5])<=.045):
            # A continuous learned initiation distance in metres. No direct
            # distance from the world: dx and trigger use estimated motion.
            advantage=.54*math.tanh(float(self.action[1]))-spare
            if self.arm=='always_early':advantage=1.
            self.choices.append([self.tick,'jump',round(advantage,6),self.features[12],self.features[18],spare])
            if advantage>0.:
                self.advance_m=spare
                return (dx+.00001-.008*self.g[2])/v
        return ref

    def advance_phase(self,*args):
        f=self.phase
        done=super().advance_phase(*args)
        # Independent of the elevation and speed guards. End recovery only
        # if both the existing stability test and position in the gait agree.
        if f>=19. and not done:
            nominal=self.phase-f
            factor=math.exp(.50*math.tanh(float(self.action[0])))
            self.phase=f+factor*nominal
            self.rhythm.append([self.tick,float(f),float(nominal),factor])
        return done
