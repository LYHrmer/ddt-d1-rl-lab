"""Continuous residual control from optical and proprioceptive history only."""
import math
import numpy as np
from .keel_policy import Keel,clip,fit
from .vault_gap import features,predict,unpack

SHAPE=(12,6)
SIZE=72
PAIRS=((2,3),(4,5),(6,7),(8,9),(10,11))


def initial(mode):
    # Shared engineering prior from the development sweep. No fitted weights.
    m=np.zeros(SHAPE)
    m[5,0],m[7,0],m[9,0]=-.48,-.45,-.12
    if mode=='shared':
        for a,b in PAIRS:m[a]=m[b]=(m[a]+m[b])*.5
    return m.ravel()


class Vault(Keel):
    def __init__(self,net,goal,mode='vault'):
        super().__init__(net,goal,'keel')
        self.arm=mode
        self.value=unpack(net['gap'])
        self.means=net['gap']['mean']
        self.matrix=np.array(net['vault']).reshape(SHAPE)
        if mode=='shared':
            self.head[:]=self.head.mean(axis=0)
        self.base=self.head.copy()
        self.early=[]
        self.preview=[]
        self.compression=self.preload
        self.gaps=None
        self.u=np.zeros(SHAPE[0])

    def choose(self,pos,v):
        if len(self.seen)<5 or not self.track:return
        if self.start is None or self.phase<15:
            self.gaps=predict(self.value,features(self,pos,v))
        if self.gaps is None:return
        front,rear=self.means if self.arm=='no_gap' else self.gaps
        z=[1.,clip(2.5*self.velocity),clip((self.means[0]-front)*24),
           clip((self.means[1]-rear)*24),clip(self.memory[2]*6),
           clip((self.goal-2.1)*5)]
        if self.arm=='rule':z[2:]=[0.]*4
        self.u=np.tanh(self.matrix@z)
        if self.arm=='no_timing':self.u[:2]=0.
        if self.arm=='no_delay':self.u[6:10]=0.

    def motion(self,dt):
        # At one or two verified detections Keel assumes zero velocity.
        # Use the preceding optical front edges for the innovation test.
        # Neither unknown landings nor distant hits certify a jump.
        if dt==0 and self.start is None and 0<len(self.track)<3 and len(self.early)>1:
            k,x=self.early[-1]
            j,y=self.early[0]
            if self.tick-k<=9 and k>j:
                t,c=self.track[-1]
                return c+clip((x-y)/(.02*(k-j)),.85)*.02*(self.tick-t)
        return super().motion(dt)

    def observe(self,view,pos,v,yaw,up):
        self.position=pos
        active=self.start is not None
        if self.arm!='no_preview':
            if active and self.phase>=41 and view and 1.62<view['distance']<2.80:
                if view['landing']=='clear' and .025<=view['height']<=.135 and view['depth']<=.19 and up>=.997 and abs(yaw)<=.045:
                    x=pos+math.cos(yaw)*view['distance']
                    if self.preview:
                        k,last,_,_=self.preview[-1]
                        dt=(self.tick-k)*.02
                        expected=last
                        if len(self.preview)>=2:
                            t,y,_,_=self.preview[-2]
                            expected+=dt*clip((last-y)/(.02*(k-t)),.85)
                        if dt>.18 or abs(x-expected)>.04:self.preview=[]
                    self.preview=(self.preview+[(self.tick,x,view['height'],view['depth'])])[-4:]
            if not active and self.preview:
                # Reuse at most four past observations. Fresh near-range
                # verification and all Keel safety guards remain mandatory.
                if not self.track and self.tick-self.preview[-1][0]<=6:
                    self.track=[(k,x) for k,x,h,d in self.preview]
                    self.seen=[(h,d) for k,x,h,d in self.preview]
                    self.centre,self.velocity,self.acc=fit(self.track)
                    self.early=[]
                self.preview=[]
        super().observe(view,pos,v,yaw,up)
        if self.reason:return
        if not active and view and 1.<view['distance']<3.55 and .025<=view['height']<=.135:
            x=view['front']*math.cos(yaw)+pos
            if self.early and (self.tick-self.early[-1][0]>9 or abs(self.early[-1][1]-x)>.17):
                self.early=[]
            self.early=(self.early+[(self.tick,x)])[-4:]
        if self.start is not None:
            self.choose(pos,v)
            e=self.events[-1]
            if not active:
                e['gaps']=self.gaps
                e['triggerDelta']=self.lead
            e['revised']=self.gaps
            e['compression']=float(self.u[1])
            self.preload=self.compression+float(self.u[1])*10.
            # Advance/retard tuck, extension and recovery independently,
            # crossfading in phase to avoid discontinuities at stage edges.
            f=self.phase
            b=clip((f-21.)/5.,1.) if f>=21 else 0.
            c=min(1.,max(0.,(f-31.)/3.))
            for j in range(2):
                t=(1.-b)*.51*self.u[2+j]+b*((1.-c)*1.75*self.u[6+j]+c*1.25*self.u[8+j])
                self.head[j,0,0]=self.base[j,0,0]+t
        else:
            self.gaps=None

    def horizon(self,v):
        self.choose(self.position,v)
        self.lead=float(self.u[0])*.045
        return super().horizon(v)+self.lead

    def update(self,view,pos,v,rot,gyro,q,rate):
        a,legs,steer=super().update(view,pos,v,rot,gyro,q,rate)
        if self.veto or self.phase<18 or self.phase>=40:return a,legs,steer
        for j in range(2):
            f=self.axles[j]
            tuck=max(0.,min(1.,(f-18.)/4.,(35.-f)/3.))
            settle=max(0.,min(1.,(f-32.)/3.,(40.-f)/3.))
            swing=.145*tuck*self.u[4+j]
            knee=.065*settle*self.u[10+j]
            a[j*3]+=swing
            a[j*3+1]+=knee
            legs[j*2:j*2+2,1]+=swing
            legs[j*2:j*2+2,2]+=knee
        return a,legs,steer
