"""Causal phase policy. Inputs are depth detections, odometry, inertial and joint signals."""
from pathlib import Path
import math
import numpy as np
from .pulse_balance import Balance
from .pulse_policy import EDGES,SCALE

ROOT=Path(__file__).parent/'results/flux'
SIZE=48


def clip(x,b=1.):
    return min(b,max(-b,x))


def estimate(track):
    """Regularized quadratic regression in seconds, anchored at most recent sample."""
    t,x=track[-1]
    if len(track)<3:return x,0.,0.
    st=su=sv=sw=sx=sy=sz=0.
    for tick,z in track:
        a=.02*(tick-t)
        b=a*a
        dx=z-x
        st+=a
        su+=b
        sv+=a*b
        sw+=b*b
        sx+=dx
        sy+=dx*a
        sz+=dx*b
    n=len(track)
    A=su-st*st/n+.0007
    B=sv-st*su/n
    C=sw-su*su/n+.00026
    D=sy-st*sx/n
    E=sz-su*sx/n
    v=clip((D*C-E*B)/(A*C-B*B),.61)
    acc=clip(2*(A*E-D*B)/(A*C-B*B),1.2)
    return x+clip((sx-st*v-.5*su*acc)/n,.008),v,acc


def init():
    return np.zeros(SIZE)


class Flux(Balance):
    def __init__(self,net,goal,mode='flux'):
        super().__init__(net,goal,mode)
        self.g=np.asarray(net['flow'])
        self.memory=np.zeros(4)
        self.support=np.zeros(4)
        self.phase=-1.
        self.stage='cruise'
        self.velocity=self.acc=self.updates=self.shift=0.
        self.track=[]
        self.events=[]
        self.reason=None

    def motion(self,dt):
        t=dt+.02*(self.tick-self.track[-1][0])
        return self.centre+clip(self.velocity*t*(.80+.07*self.g[0])+
                                self.acc*t*t*(.35+.08*self.g[1]),.32)

    def observe(self,view,pos,v,yaw,up):
        active=self.start is not None
        if active and (self.mode=='no_update' or self.phase>=15):return
        if view and (.65 if active else .96)<view['distance']<(1.7 if active else 2.8):
            x=view['distance']*math.cos(yaw)+pos
            if view['landing']!='clear' or not .025<=view['height']<=.135 or view['depth']>.19:
                if not active and view['distance']<1.7:self.reason='landing'
            elif self.track and abs(self.track[-1][1]-x)>.04:
                if not active:self.reason='inconsistent'
            else:
                self.track=(self.track+[(self.tick,x)])[-12:]
                self.centre,self.velocity,self.acc=estimate(self.track)
                if self.mode=='no_memory':
                    self.centre,self.velocity,self.acc=x,0.,0.
                if active:
                    self.updates+=1
                else:
                    self.seen=(self.seen+[(view['height'],view['depth'])])[-5:]
                    if len(self.seen)>=3:
                        h,d=np.median(self.seen,axis=0)
                        self.relief=clip((h-.095)*20+(d-.05)*4)
                        if view['distance']<=1.62 and abs(h-view['height'])<.015 and abs(d-view['depth'])<.035:
                            self.verified=True
        if active or len(self.seen)<5 or self.reason:return
        trigger=max(1.08,v*self.horizon(v)+.008*self.g[2])
        dx=self.motion(0)-pos
        if dx<=trigger:
            if not self.verified:self.reason='unverified'
            elif dx<trigger-.047:self.reason='late'
            elif abs(v-self.goal)>.105:self.reason='speed'
            elif up<.997:self.reason='tilt'
            elif abs(yaw)>.045:self.reason='heading'
            else:
                self.start=self.tick
                self.phase=0.
                self.shift=0.
                self.updates=0
                self.origin=pos
                self.events.append(dict(t=(self.tick-1)*.02,speed=v,dist=dx,velocity=self.velocity,
                                        plan=self.motion(.56)-pos,stages={},updates=0))

    def advance_phase(self,pos,v,q,rate,pitch,gyro):
        g=self.g
        f=self.phase
        elapsed=(self.tick-self.start)*.02
        # The predicted rail crossing moves with each exposure. Change compression
        # duration instead of stretching the high-force part of the launch.
        remain=max(0.,.56-elapsed)
        self.shift=self.motion(remain)-self.origin-(.60*self.goal-.016)
        knee=(q[2]+q[6]+q[10]+q[14])*.25
        flex=(rate[2]+rate[6]+rate[10]+rate[14])*.25
        m0,m1,m2,m3=self.memory
        if self.mode=='fixed':
            self.phase=self.tick-self.start
            return self.phase>=50
        if f<13:
            ahead=clip(self.shift/max(.032,.02*(self.goal-self.velocity)),5.)
            lead=ahead*(.86+.09*g[3])+.22*g[4]+.25*g[5]*self.relief+.20*g[6]*m2
            step=clip((13-f)/max(.6,14+lead-elapsed*50),1.48)
            self.phase=min(13.,f+max(.48,step))
            if self.phase>12.57:self.phase=13.
        elif f<19:
            drive=(knee+1.60)*2.5+flex*.075+pitch*4
            self.phase=min(19.,f+1.+.13*math.tanh(.42*drive+.23*g[7]+.3*g[8]*drive+.25*g[9]*m2))
            if self.phase>18.55:self.phase=19.
        elif f<22:
            self.phase=min(22.,f+1.+.09*math.tanh(.2*flex+.2*g[10]*m2+.2*g[11]))
            if self.phase>21.6:self.phase=22.
        elif f<31:
            # Extend the front pair when the predicted rail has moved behind it.
            distance=self.motion(.04)-pos
            z=clip((distance-(31-f)*.046+.06)*7)
            inc=math.tanh(-.52*z+.3*g[12]*z+.23*g[13]+.24*g[14]*m2+
                          .25*g[15]*pitch*12+.2*g[16]*self.relief+.24*g[17]*self.velocity*3)
            self.phase=min(31.,f+1+.32*inc)
            if self.phase>30.55:self.phase=31.
        elif f<35:
            inc=math.tanh(.35*gyro[1]+.22*g[18]+.27*g[19]*m2+.26*g[20]*m3)
            self.phase=min(35.,f+1+.24*inc)
            if self.phase>34.54:self.phase=35.
        else:
            # A learned settling score, with no clock deadline or automatic reset.
            err=abs(pitch)*16+abs(gyro[1])*.38+abs(knee+1.54)*5+abs(flex)*.21
            inc=math.tanh(.4-.56*err+.34*g[21]+.24*g[22]*m3+.24*g[23]*m2)
            self.phase=f+1+.38*inc
            return self.phase>=41 and err+.24*abs(m3)+abs(v-self.goal)*1.2<.46+.14*math.tanh(g[24])
        return False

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
        if self.mode=='no_memory':self.memory[:]=0
        self.observe(view,pos,v,yaw,rot[8])
        if self.reason:
            self.veto=True
            return np.zeros(6),np.zeros((4,3)),0.
        if self.start is not None and self.tick>self.start and self.advance_phase(pos,v,q,rate,pitch,gyro):
            self.events[-1]['duration']=self.tick-self.start
            self.reset()
            self.phase=-1.
            self.track=[]
            self.velocity=self.acc=self.shift=0.
        f=self.phase
        self.stage=('cruise' if f<0 else 'load' if f<13 else 'push' if f<19 else
                    'tuck' if f<31 else 'extend' if f<35 else 'recover')
        if f>=0:
            e=self.events[-1]
            e['stages'].setdefault(self.stage,self.tick-self.start)
            e.update(updates=self.updates,corrected=self.motion(.56-(self.tick-self.start)*.02)-self.origin
                     if f<15 else e['corrected'])
        self.com=rot.reshape(3,3)@(self.fk[:,0]+self.fk[:,1:]@q)
        m0,m1,m2,m3=self.memory
        if f<0:
            aim=min(self.goal,self.tick*.060)
            u=13.79*aim+.4+clip((aim-v)*6,2.)
            a=np.array([0.,0.,u,0.,0.,u])
            legs=np.zeros((4,3))
        else:
            bend=(q[2]+q[6]-q[10]-q[14])*.5
            spin=(rate[3]+rate[7]-rate[11]-rate[15])*.5
            z=np.clip([pitch*12,gyro[1]*.32,(self.goal-v)*4,bend*6,spin*.12,
                       self.relief,(self.goal-2.1)*4,roll*16,gyro[0]*.4,self.com[0]*12,self.com[1]*15],-1.5,1.5)
            # Bank of learned motor postures inherited from Pulse. The current
            # latent phase, not elapsed time, selects the posture.
            i=np.searchsorted(EDGES,f+.38,side='right')-1
            a=(self.ref[i]+z@self.W)*SCALE
            a[[2,5]]+=13.79*self.goal+.4
            residual=math.tanh(g[29]*m2+g[30]*m3+g[31]*self.velocity*3+g[32]*clip(self.shift*8))
            a[1]+=.026*residual
            a[4]-=.026*residual
            a[2]+=.62*residual
            a[5]-=.62*residual
            if 21<=f<35:
                a[4]+=.022*(g[33]+g[34]*self.relief)
                a[3]+=.022*(g[35]+g[36]*self.velocity*3)
            hip=self.w[-4]*z[7]*.028+self.w[-3]*z[8]*.022
            lateral=self.w[-2]*z[7]*.042+self.w[-1]*z[8]*.031
            legs=np.array([[hip,a[j],a[j+1]+sign*lateral] for j in (0,3) for sign in (-1,1)])
        feat=np.clip([y*8,vy*7,rot[3]*25,gyro[2]*4,rot[7]*15,self.com[1]*20],-1.5,1.5)
        ds,hip,lean=np.tanh(self.gain[int(f>=0)]@feat)
        hip+=.4*math.tanh(g[37]*m0+g[38]*m1+g[39]*feat[4])
        lean+=.45*math.tanh(g[40]*m0+g[41]*m1+g[42]*feat[4])
        legs[:,0]+=.04*hip
        legs[:,2]+=.045*lean*np.array([-1,1,-1,1])
        corr=math.tanh((g[43]*.5-.6)*m0+g[44]*.5*m1+g[45]*.6*feat[1]+
                       (g[46]*.6-.48)*feat[2]+g[47]*.4*feat[3])
        steer=clip(clip(-12*yaw-1.4*gyro[2],2.)+3.4*ds+1.6*corr,4.)
        if len(g)>SIZE:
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
