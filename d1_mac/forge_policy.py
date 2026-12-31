"""Continuous 50 Hz motor readout on a recurrent sensor representation."""
import numpy as np
from .nova_policy import Nova,feedback,step
from .kite_input import SCALE

K=14
M=K*6
SIZE=M+6*4+9+9+4
def project(h,c,w):
    d=h-c
    z=-3.*np.einsum('ij,ij->i',d,d)/w
    p=np.exp(z-z.max())
    return p/p.sum()

def features(a,x,p,z):
    return np.concatenate([a.h,z,x[:22],p,a.route_h[:4],a.memory2,[1.]])

def approach(a,x):
    return np.array([1.,*x[:6],*x[12:22],x[34],*a.memory2,float(bool(a.events)),x[0]*x[1],x[1]*x[1]])

class Forge(Nova):
    def __init__(self,net,goal,mode='forge'):
        super().__init__(net,goal,'forge')
        self.variant=mode
        config=net['forge'] if 'forge' in net else net['nova']['forge']
        self.c=np.array(config['centers'])
        self.width=np.array(config['width'])
        self.fitted=np.array(config['mean'])
        self.wgt=np.array(config['weights'])
        self.action=self.wgt[:M].reshape(K,6)
        self.sense=self.wgt[M:M+24].reshape(6,4)
        self.link=self.wgt[M+24:M+33]
        self.recover=self.wgt[M+33:M+42]
        self.leave=self.wgt[-4:]
        delta=13.79*goal+.4
        self.lo=np.array([-.25,-.4,-34.-delta]*2)/SCALE
        self.hi=np.array([.25,.4,34.-delta]*2)/SCALE
        self.memory2=np.zeros(4)
        self.observe_motor=None
        self.raw=None
        self.shift_m=self.drive=0.
        self.decoder=None
        self.predict=None
        self.post=np.zeros(9)
        if 'latent' in config:
            self.decoder=np.asarray(config['latent']) if mode!='old_readout' else None
            self.predict=np.asarray(config['response'])
            self.reach=np.asarray(config['reach'])
            opt=np.asarray(config['refine'])
            self.speed_map=opt[:M].reshape(K,6)
            self.adapt=opt[M:M+9]
            self.preview_gain=opt[M+9:M+18]
            self.lift=opt[M+18:M+21]
            self.next_state=np.zeros(4)
        self.anticipate=False
        self.alt=config.get('alt',{})
        self.power=np.asarray(config['power']) if 'power' in config and mode!='no_power' else None

    def decide(self,x,v,yaw,up):
        self.raw=x
        # Integrate the actual response during the previous crossing.
        # The estimator is gated by command activity, never by contact truth.
        if self.start is not None:
            self.memory2=.94*self.memory2+.06*np.array([x[1],x[2],abs(x[3]),.5*(x[16]+x[21])])
        z=self.memory2
        move=np.array([1.,x[0],x[1],x[6],x[7],x[8],x[11],z[0],z[1]])
        self.shift_m=float(np.clip(self.link@move,-.055,.055))
        self.anticipate=self.predict is not None and (x[31]<1.6 or bool(self.events))
        if self.predict is not None:
            # Predict under the preceding proposed traction trim.
            # Re-evaluate before launch and during the entire recovery.
            vector=approach(self,x)
            speed,tilt,pitch_rate=np.einsum('ij,j->i',self.predict,np.append(vector,self.drive))
            reach=float(np.dot(self.reach,vector))
            self.next_state=np.clip([speed,tilt,pitch_rate,(reach-.65)*3.],-1.6,1.6)
            if self.variant=='no_forecast':self.next_state.fill(0.)
            self.post=np.array([1.,x[0],x[1],*self.next_state,z[0],z[1]])
            correction=float(np.dot(self.preview_gain,self.post))
            self.shift_m=float(np.clip(self.shift_m+correction,-.055,.055))
        if self.variant=='fixed_lead':self.shift_m=self.alt['lead']
        if self.variant=='no_timing':self.shift_m=0.
        start=self.entry[0]
        self.entry[0]+=self.shift_m
        super().decide(x,v,yaw,up)
        self.entry[0]=start
        if self.tick==self.start:
            self.events[-1]['extra']=self.shift_m
        if self.variant!='no_timing':
            self.release+=self.leave@[1.,x[1],x[2],x[3]]
        self.drive=0.
        # Dedicated continuous traction command across the hand-off to cruise.
        # It cannot change the emergency brake latch or the safety conditions.
        if (self.events or self.anticipate) and self.variant!='no_drive':
            f=[1.,x[0],x[1],x[2],x[3],x[16]+x[21],z[0],z[1],z[2]]
            self.drive=float(np.clip(self.recover@f,-1.8,1.8)) if self.events else 0.
            if self.predict is not None:
                self.drive=float(np.clip(self.drive+self.adapt@self.post,-1.8,1.8))

    def finish(self):
        if self.variant in ('no_carry','no_memory'):self.memory2.fill(0.)
        if self.variant=='no_carry':self.route_h.fill(0.)

    def motor(self,x):
        self.h,z,o=step(self.body,x[:22],self.h)
        if self.release>0.:
            self.events[-1].update(duration=self.tick-self.start,updates=self.updates,release=self.release)
            self.agency['exits']+=1
            self.finish()
            self.reset()
            self.track=[]
            self.velocity=self.acc=self.shift=0.
            self.phase=-1.
            return None
        p=project(self.h,self.c,self.width)
        replace=self.variant=='no_motor' or (self.variant=='late_motor' and len(self.events)==1)
        if self.decoder is None or replace or self.observe_motor:
            # The teacher is used only for training, diagnostic taps and ablations.
            base=o[:6]+np.einsum('ij,j->i',self.adjustment[:,:64],z)+self.adjustment[:,64]
            raw=base+np.einsum('ij,j->i',self.readout,feedback(x,self.route_h,base))
        if self.decoder is None:
            offset=raw-p@self.fitted
            signals=[x[1],x[2],x[3],self.memory2[0]]
            u=p@self.action+offset+self.sense@signals
        else:
            u=np.einsum('ij,j->i',self.decoder,features(self,x,p,z))
        if self.predict is not None:
            # Smooth bilinear modulation by command speed, and measured response.
            coord=0. if self.variant=='flat_speed' else x[0]
            amplitude=np.tanh(self.lift@[coord,self.memory2[0],self.memory2[1]])+coord
            u=u+amplitude*np.einsum('i,ij->j',p,self.speed_map)
        if self.power is not None:
            # Shared and axle-differential wheel power channels. No phase or
            # guessed contact flags. Inputs are current proprioception, commands
            # from the direct decoder and their measured history.
            wheel=.5*(u[2]+u[5])
            inp=[1.,x[0],x[1],x[2],x[3],.5*(x[13]+x[18]),.5*(x[15]+x[20]),
                 .5*(x[16]+x[21]),x[16]-x[21],wheel,min(0.,wheel)*x[0],self.memory2[0]]
            common,diff=np.tanh(np.einsum('ij,j->i',self.power,inp))
            u[2]+=.78*common+.25*diff
            u[5]+=.78*common-.25*diff
        self.z=z
        self.intent=u
        if replace:u=raw
        if self.variant=='mean':u=np.asarray(self.alt['all'])
        if self.variant=='matched':
            i=np.argmin(np.sum((self.h-self.alt['centres'])**2,axis=1))
            u=np.asarray(self.alt['means'][i])
        bounded=np.clip(u,self.lo,self.hi)
        self.agency['bounded']+=int(np.count_nonzero(u!=bounded))
        if self.observe_motor:self.observe_motor(self,bounded,np.clip(raw,self.lo,self.hi),p)
        return bounded

    def update(self,*args):
        delta,legs,steer=super().update(*args)
        if self.stage=='cruise' and not self.reason and (self.events or self.anticipate):
            delta[2::3]=np.clip(delta[2::3]+self.drive,-34.,34.)
        return delta,legs,steer
