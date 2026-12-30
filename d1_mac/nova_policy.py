"""Causal 50 Hz D1 policy. No phase clock, trajectory player or discrete action bank."""
import math
import numpy as np
from .kite_input import SCALE
from .kite_policy import Kite,step
from .keel_policy import fit
from .vault_policy import Vault,clip
from .nova_input import packet,boundary

NG=5*16
SIZE=NG+6*20

def recurrent(w,x,h):
    wi,wh,bi,bh=w
    a=np.einsum('ij,j->i',wi,x)+bi
    d=np.einsum('ij,j->i',wh,h)+bh
    gate=1./(1.+np.exp(-np.clip(a[:48]+d[:48],-60,60)))
    n=np.tanh(a[48:]+gate[:24]*d[48:])
    return n+gate[24:]*(h-n)

def feedback(x,h,u):
    # Signed and half-wave responses to motor demand and measured wheel lag.
    # All coefficients, including both directions of every channel, are free.
    a,b,c,d,e,f=np.clip(u,-1.,1.)
    p=min(0.,f); q=min(0.,x[21])
    return [1.,a,b,c,d,e,f,p,q,p*x[0],q*x[0],min(0.,e),max(0.,b),
            min(0.,b),x[2],x[3],x[9],x[7],h[2],h[3]]

class Nova(Kite):
    def __init__(self,net,goal,mode='nova'):
        super().__init__(net,goal,mode)
        w=net['nova']
        self.encoder=list(map(np.asarray,w['encoder']))
        self.terminal,self.intercept=w['terminal']
        self.entry=np.asarray(w['boundary'])
        self.route_h=np.zeros(24)
        self.last=np.zeros(6)
        t=np.asarray(w['theta'])
        self.gate=t[:NG].reshape(5,16)
        self.readout=t[NG:].reshape(6,20)
        self.decisions=[]
        self.agency=dict(packets=0,wait=0,requests=0,exits=0,bounded=0,denied=0,carry=0)
        self.bank=w.get('averages')
        self.tap=None

    def motion(self,dt):
        return super().motion(dt) if self.track else self.position

    def observe(self,view,pos,v,yaw,up):
        # Optical acquisition stays live across recovery and the next approach.
        self.position=pos
        self.preview_track(view,pos,yaw,up)
        self.guard(view,pos,v,yaw)
        if self.reason:return
        active=self.start is not None
        if view and (.65 if active else .96)<view['distance']<(1.7 if active else 2.8):
            x=view['distance']*math.cos(yaw)+pos
            if view['landing']!='clear' or not .025<=view['height']<=.135 or view['depth']>.19:
                if not active and view['distance']<1.7:self.reason='landing'
            elif self.track and abs(self.motion(0)-x)>.04:
                if not active:self.reason='inconsistent'
            else:
                self.track=(self.track+[(self.tick,x)])[-10:]
                self.centre,self.velocity,self.acc=fit(self.track)
                if active:self.updates+=1
                else:
                    self.seen=(self.seen+[(view['height'],view['depth'])])[-5:]
                    if len(self.seen)>=3:
                        h,d=np.median(self.seen,axis=0)
                        self.relief=clip((h-.095)*20+(d-.05)*4)
                        if view['distance']<=1.62 and abs(h-view['height'])<.015 and abs(d-view['depth'])<.035:
                            self.verified=True
        if not active and view and 1.<view['distance']<3.55 and .025<=view['height']<=.135:
            x=view['front']*math.cos(yaw)+pos
            if self.early and (self.tick-self.early[-1][0]>9 or abs(x-self.early[-1][1])>.17):self.early=[]
            self.early=(self.early+[(self.tick,x)])[-4:]

    def decide(self,x,v,yaw,up):
        if self.arm=='no_memory':self.route_h.fill(0.)
        h=self.route_h=recurrent(self.encoder,x,self.route_h)
        self.agency['packets']+=1
        z=[1.,*x[:4],*x[6:10],x[11],x[26],x[32],*h[:4]]
        lead,exit_bias,hazard,force,slow=np.einsum('ij,j->i',self.gate,z)
        self.release=float(np.dot(self.terminal,h)+self.intercept+exit_bias)
        self.brake_bias=clip(self.brake_bias+force)
        if self.start is not None or self.reason:return
        if len(self.beams)>=2:
            k,d=self.beams[-1][:2]
            t,c=self.beams[0][:2]
            if d-self.position+.02*(self.tick-k)*clip((d-c)/(.02*max(1,k-t)),.85)<=2.8:
                self.reduce=max(0.,min(1.,self.reduce+slow))
                if self.signal+hazard>0.:
                    self.reason='forecast'
                    return
        if len(self.seen)<5:return
        dx=self.motion(0.)-self.position
        # The old trigger only bounds the late veto. It cannot initiate a jump.
        deadline=max(1.08,v*Vault.horizon(self,v)+.008*self.g[2])-.047
        target=self.entry@boundary(v,x)+lead
        request=dx<=target
        self.agency['requests']+=int(request)
        if dx<deadline:self.reason='late'
        elif not request:
            self.agency['wait']+=1
            return
        elif not self.verified:self.reason='unverified'
        elif abs(v-self.goal)>.105:self.reason='speed'
        elif up<.997:self.reason='tilt'
        elif abs(yaw)>.045:self.reason='heading'
        else:
            self.start=self.tick
            self.phase=self.shift=self.updates=0
            self.origin=self.position
            self.h.fill(0.)
            self.beams=[]
            self.agency['carry']+=int(bool(self.events))
            self.events.append(dict(t=(self.tick-1)*.02,speed=v,dist=dx,velocity=self.velocity,
                plan=self.motion(.56)-self.position,stages={},updates=0,lead=lead,target=target,limit=deadline))
        if self.reason:self.agency['denied']+=1
        self.decisions.append([self.tick,target,dx,self.reason])

    def motor(self,x):
        self.h,z,o=step(self.body,x[:22],self.h)
        base=o[:6]+np.einsum('ij,j->i',self.adjustment[:,:64],z)+self.adjustment[:,64]
        u=base+np.einsum('ij,j->i',self.readout,feedback(x,self.route_h,base))
        end=self.release>0.
        if self.arm=='old_exit':end=o[6]>0.
        # Phase indices may be used only by the explicitly clocked ablation.
        if self.arm=='sequence':
            j=self.tick-self.start
            u=np.array(self.bank['ticks'][min(j,len(self.bank['ticks'])-1)])
            end=j>=self.bank['duration']
        elif self.arm=='mean':u=np.array(self.bank['all'])
        elif self.arm=='matched':
            j=np.argmin(np.sum((self.h-self.bank['centres'])**2,axis=1))
            u=np.array(self.bank['means'][j])
        if end:
            self.events[-1].update(duration=self.tick-self.start,updates=self.updates,release=self.release)
            self.agency['exits']+=1
            if self.arm=='no_carry':self.route_h.fill(0.)
            self.reset()
            self.track=[]
            self.velocity=self.acc=self.shift=0.
            self.phase=-1.
            return None
        delta=13.79*self.goal+.4
        lo=np.array([-.25,-.4,-34.-delta]*2)/SCALE
        hi=np.array([.25,.4,34.-delta]*2)/SCALE
        bounded=np.clip(u,lo,hi)
        self.agency['bounded']+=int(np.count_nonzero(u!=bounded))
        if self.tap:self.tap(self,bounded,base,x)
        return bounded

    def update(self,view,pos,v,rot,gyro,q,rate):
        self.tick+=1
        yaw=math.atan2(rot[3],rot[0])
        roll=math.atan2(rot[7],rot[8])
        pitch=math.asin(clip(-rot[6]))
        g=self.g
        y,vy=self.lateral
        inputs=np.array([yaw*24,gyro[2]*3,pitch*12,gyro[1]*.4])
        decay=.76+.14*np.tanh(g[25:29])
        self.memory=decay*self.memory+(1-decay)*np.clip(inputs,-1.5,1.5)
        self.position=pos
        if not self.reason:
            self.signal=0.
            self.optics(view,pos,yaw,v,rot,gyro)
            if self.reason=='forecast':self.reason=None
            self.observe(view,pos,v,yaw,rot[8])
        x=packet(self,pos,v,rot,gyro,q,rate,self.start is not None)
        self.decide(x,v,yaw,rot[8])
        if self.reason:return self.brake(v,gyro,rot)
        u=self.motor(x) if self.start is not None else None
        self.last=u.copy() if u is not None else np.zeros(6)
        self.stage='cruise' if u is None else 'gru'
        self.com=rot.reshape(3,3)@(self.fk[:,0]+self.fk[:,1:]@q)
        m0,m1,m2,m3=self.memory
        if u is None:
            aim=min(self.goal,self.tick*.060)
            speed=13.79*aim+.4+clip((aim-v)*6,2.)-1.35*self.reduce
            a=np.array([0.,0.,speed,0.,0.,speed])
            legs=np.zeros((4,3))
        else:
            a=u*SCALE
            a[[2,5]]+=13.79*self.goal+.4
            self.effects.append([self.tick,self.tick-self.start,*u.tolist()])
            roll_z=clip(roll*16,1.5)
            gyro_z=clip(gyro[0]*.4,1.5)
            hip=self.w[-4]*roll_z*.028+self.w[-3]*gyro_z*.022
            lateral=self.w[-2]*roll_z*.042+self.w[-1]*gyro_z*.031
            legs=np.array([[hip,a[j],a[j+1]+sign*lateral] for j in (0,3) for sign in (-1,1)])
        feat=np.clip([y*8,vy*7,rot[3]*25,gyro[2]*4,rot[7]*15,self.com[1]*20],-1.5,1.5)
        ds,hip,lean=np.tanh(self.gain[int(u is not None)]@feat)
        hip+=.4*math.tanh(g[37]*m0+g[38]*m1+g[39]*feat[4])
        lean+=.45*math.tanh(g[40]*m0+g[41]*m1+g[42]*feat[4])
        legs[:,0]+=.04*hip
        legs[:,2]+=.045*lean*np.array([-1,1,-1,1])
        corr=math.tanh((g[43]*.5-.6)*m0+g[44]*.5*m1+g[45]*.6*feat[1]+
                       (g[46]*.6-.48)*feat[2]+g[47]*.4*feat[3])
        steer=clip(clip(-12*yaw-1.4*gyro[2],2.)+3.4*ds+1.6*corr,4.)
        if len(g)>48:
            # Delayed roll and differential knee deflection capture asymmetric
            # contact dynamics without a terrain probe or contact indicators.
            u=np.clip([gyro[0]*1.4,roll*18,(q[2]-q[6])*12,(q[10]-q[14])*12],-1.5,1.5)
            decay=.66+.25*np.tanh(g[48:52])
            self.support=decay*self.support+(1-decay)*u
            if self.mode=='no_memory':self.support[:]=0
            state=np.r_[self.support,feat[1:4]]
            dh,dl,dr,ds=np.tanh(g[52:].reshape(4,7)@state)
            legs[:,0]+=.038*dh
            legs[:,2]+=.067*np.array([-dl,dl,-dr,dr])
            steer=clip(steer+2.2*ds,4.)
        legs=np.clip(legs,[-.25,-.25,-.4],[.25,.25,.4])
        return a,legs,steer
