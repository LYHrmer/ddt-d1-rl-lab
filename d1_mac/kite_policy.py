"""50 Hz deployment. No phase coordinate or reference trajectory for the GRU."""
import math
import numpy as np
from .kite_input import sensed,SCALE
from .keel_policy import Keel,fit
from .vault_policy import Vault,clip
from .vista_policy import basis,predict

def step(weights,x,h):
    wi,wh,bi,bh,w,b,wo,bo=weights
    a=np.einsum("ij,j->i",wi,x)+bi
    d=np.einsum("ij,j->i",wh,h)+bh
    gates=1./(1.+np.exp(-np.clip(a[:128]+d[:128],-60,60)))
    n=np.tanh(a[128:]+gates[:64]*d[128:])
    h=n+gates[64:]*(h-n)
    z=np.tanh(np.einsum("ij,j->i",w,np.concatenate([h,x]))+b)
    return h,z,np.einsum("ij,j->i",wo,z)+bo

class Kite(Vault):
    def __init__(self,net,goal,mode='kite'):
        super().__init__(net,goal)
        # Keep calibration, lateral feedback and Keel safety only.
        del self.ref,self.W
        self.arm=mode
        self.cfg=net['kite']
        self.body=list(map(np.asarray,self.cfg['body']))
        self.stop=list(map(np.asarray,self.cfg['stop']))
        self.route=np.asarray(self.cfg['route'])
        self.adjustment=np.asarray(self.cfg['adjust'])
        self.h=np.zeros(64)
        self.relief=0.
        self.beams=[]
        self.effects=[]
        self.stop_trace=[]
        self.proposals=[]
        self.signal=self.reduce=0.
        self.brake_bias=0.
        self.record=None
        self.optical_log=None
        self.noise=None

    def optics(self,view,pos,yaw,v,r,g):
        b=self.beams
        k=self.tick
        if b and k-b[-1][0]>12:b=[]
        if view and .95<view['distance']<3.62:
            x=pos+view['front']*math.cos(yaw)
            if b and abs(b[-1][1]-x)>.18:b=[]
            w=view['width'];y=view['lateral']
            def overlap(c):
                c-=view['front']*math.tan(yaw)
                return max(0.,min(y+w/2,c+.065)-max(y-w/2,c-.065))/.13
            b=(b+[(k,x,view['height'],view['depth'],float(view['landing']=='clear'),
                   w,y,float(view['clipped']),overlap(.2),overlap(-.2))])[-12:]
        self.beams=b
        self.reduce=0.
        if len(b)<2:return
        t,x,h,d,clear,w,y,c,l,right=b[-1]
        age=.02*(k-t)
        dv=clip((x-b[0][1])/(.02*max(1,t-b[0][0])),.85)
        front=x-pos+age*dv
        if front>2.8:return
        pitch=-r[6];rate=g[1];after=bool(self.events)
        stop=sum(p*q for p,q in zip(self.cfg['reach'],basis(v,after,pitch,rate)))
        margin=front-.46-stop-.12*v+min(0.,dv)*.6
        recent=b[-4:]
        def mean(j):return sum(a[j] for a in recent)/len(recent)
        f=np.array([v,self.goal,float(after),pitch,rate,yaw,h,d,clear,mean(2),mean(3),dv,
                  w,y,c,l,right,mean(5),margin,stop,front,0.,0.,0.,0.,0.,age,len(b)])
        z=np.clip([1.,float(after),pitch*16,rate*.6,(v-2.1)*5,(h-.12)*25,(d-.14)*12,dv*2,margin,w-1],-1.5,1.5)
        u=np.tanh(self.route[1:]@z)
        self.signal=predict(self.stop,f)+.12*u[0]
        self.brake_bias=u[1]
        if self.optical_log is not None:self.optical_log.append([self.signal,self.brake_bias,max(0.,u[2])])
        if self.arm=='all_mean':
            self.signal,self.brake_bias,u[2]=self.cfg['averages']['optical']
        if self.arm=='no_brake':return
        # Do not apply longitudinal braking in flight. A queued hazard is
        # assessed from recent beams on the first released packet.
        if self.start is None:
            self.reduce=max(0.,u[2])
            if self.signal>0.:self.reason='forecast'

    def brake(self,v,gyro,rot):
        if self.reason!='forecast':return super().brake(v,gyro,rot)
        if not self.braking:self.stop_speed=max(0.,v)
        self.braking+=1
        self.veto=True
        self.stage='brake'
        after=bool(self.events)
        decel=(.065 if after else .20)*(1.+.16*self.brake_bias)
        self.stop_speed=max(0.,min(self.stop_speed,v+.09)-decel)
        u=max(0.,13.79*self.stop_speed+clip(5*(self.stop_speed-v),1.5))
        fade=max(0.,min(1.,(35-self.braking)/12))
        lean=clip(rot[6]-fade*(.085 if after else 0.)*gyro[1],.17 if after else .14)
        legs=np.zeros((4,3));legs[:,1]=lean
        self.stop_trace.append([self.tick,decel,lean,u])
        return np.array([0.,0.,u,0.,0.,u]),legs,0.

    def preview_track(self,view,pos,yaw,up):
        if self.start is None:
            if self.preview and self.tick-self.preview[-1][0]<=6:
                self.track=[(k,x) for k,x,h,d in self.preview]
                self.seen=[(h,d) for k,x,h,d in self.preview]
                self.centre,self.velocity,self.acc=fit(self.track)
                self.early=[]
            self.preview=[]
        elif view and 1.22<view['distance']<2.8 and view['landing']=='clear' and .025<=view['height']<=.135 and view['depth']<=.19 and up>=.997 and abs(yaw)<=.045:
            x=pos+math.cos(yaw)*view['distance']
            if self.preview:
                k,last,_,_=self.preview[-1]
                dt=(self.tick-k)*.02
                speed=0.
                if len(self.preview)>=2:
                    t,y,_,_=self.preview[-2]
                    speed=clip((last-y)/(.02*(k-t)),.85)
                if dt>.18 or abs(x-last-speed*dt)>.04:self.preview=[]
            self.preview=(self.preview+[(self.tick,x,view['height'],view['depth'])])[-4:]

    def horizon(self,v):
        # Last-safe boundary identical to Span. Prior to it, the actor can
        # launch anywhere in the optically verified interval or keep waiting.
        ref=super().horizon(v)
        dx=self.motion(0)-self.position
        trigger=max(1.08,v*ref+.008*self.g[2])
        spare=dx-trigger
        future=self.motion(.02)-self.position-.02*v-trigger
        self.lead_m=0.
        if 0.<spare<.013 and future<-.030:
            ref+=(spare+.0001)/max(v,1.)
        elif self.verified and spare>0. and future>=-.045 and abs(v-self.goal)<=.105 and self.safe:
            z=[1.,(self.goal-2.1)*4.,self.velocity*2.,self.acc*.55,self.relief,
                clip((self.motion(.56)-self.position-.6*self.goal)*6),spare*5.,
                (v-self.goal)*7,self.memory[2]*5.,float(bool(self.events))]
            lead=.54*math.tanh(self.route[0]@z)
            if self.arm=="all_mean":lead=self.cfg["averages"]["lead"]
            self.proposals.append([self.tick,spare,lead])
            if self.arm!='no_timing' and lead>spare:
                self.lead_m=spare
                ref=(dx+.00001-.008*self.g[2])/v
        return ref

    def observe(self,view,pos,v,yaw,up):
        self.position=pos
        self.safe=up>=.997 and abs(yaw)<=.045
        self.preview_track(view,pos,yaw,up)
        active=self.start is not None
        Keel.observe(self,view,pos,v,yaw,up)
        if self.reason:return
        if not active and view and 1.<view['distance']<3.55 and .025<=view['height']<=.135:
            x=view['front']*math.cos(yaw)+pos
            if self.early and (self.tick-self.early[-1][0]>9 or abs(x-self.early[-1][1])>.17):self.early=[]
            self.early=(self.early+[(self.tick,x)])[-4:]
        if self.start==self.tick:
            self.h.fill(0.)
            self.beams=[]
            self.events[-1]['lead']=self.lead_m

    def motor(self,x):
        if self.arm=='no_memory':self.h.fill(0.)
        self.h,z,out=step(self.body,x,self.h)
        out[:6]+=np.einsum("ij,j->i",self.adjustment[:,:64],z)+self.adjustment[:,64]
        if self.noise is not None:out[:6]+=self.noise(self.tick)
        if self.record is not None:self.record(self.tick,x,z,out.copy())
        elapsed=self.tick-self.start
        if self.arm in ('mean','sequence','matched','all_mean'):
            bank=self.cfg['averages']
            if self.arm=='all_mean':
                u=bank['all']
                out[6]=bank['release']
            elif self.arm=='mean':u=bank['all']
            elif self.arm=='sequence':
                u=bank['ticks'][min(elapsed,len(bank['ticks'])-1)]
                out[6]=1. if elapsed>=bank['duration'] else -1.
            else:
                centres=np.asarray(bank['centres'])
                u=bank['means'][int(np.argmin(((self.h-centres)**2).sum(1)))]
            out[:6]=u
        if self.arm=='tied':out[:3]=out[3:6]=(out[:3]+out[3:6])*.5
        if out[6]>0.:
            self.events[-1].update(duration=elapsed,updates=self.updates)
            self.reset()
            self.track=[]
            self.velocity=self.acc=self.shift=0.
            self.phase=-1.
            return None
        return out[:6]

    def update(self,view,pos,v,rot,gyro,q,rate):
        self.tick+=1
        if self.reason:return self.brake(v,gyro,rot)
        yaw=math.atan2(rot[3],rot[0])
        roll=math.atan2(rot[7],rot[8])
        pitch=math.asin(clip(-rot[6]))
        g=self.g
        y,vy=self.lateral
        inputs=np.array([yaw*24,gyro[2]*3,pitch*12,gyro[1]*.4])
        decay=.76+.14*np.tanh(g[25:29])
        self.memory=decay*self.memory+(1-decay)*np.clip(inputs,-1.5,1.5)
        self.optics(view,pos,yaw,v,rot,gyro)
        if not self.reason:self.observe(view,pos,v,yaw,rot[8])
        if self.reason:return self.brake(v,gyro,rot)
        u=None
        if self.start is not None:
            u=self.motor(sensed(self,pos,v,rot,gyro,q,rate))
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
        return a,legs,steer
