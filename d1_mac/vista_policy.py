"""Vista, a sensor-only controller. No scene, task label, dynamics or contact bus."""
import math
import numpy as np
from .cedar_policy import Cedar
from .flux_policy import clip


def basis(v,after,pitch,rate):
    return [1.,v,v*v,float(after),v*after,pitch,rate]


def predict(head,x):
    scale,offset,w,b,out,c=head
    return float(out@np.tanh(w@np.clip((x-offset)*scale,-4.,4.)+b)+c)


class Vista(Cedar):
    def __init__(self,net,goal,mode='vista'):
        super().__init__(net,goal,{'no_memory':'no_memory','no_motor':'hold'}.get(mode,'cedar'))
        self.vista=net['vista']
        self.arm=mode
        self.beams=[]
        self.choices=[]
        self.explore=None
        self.heads={k:[np.asarray(p) for p in h] for k,h in self.vista.get('heads',{}).items()}
        self.model_c[2][[1,2,11,12]]=0.
        self.signal=0.
        self.advance_m=0.
        # Low-dimensional motor policy search: separate axle recovery knots,
        # wheel-speed error feedback and recurrent intervention amplitude.
        profile=self.vista.get('profile')
        if profile is not None and self.arm!='no_motor':
            self.ref=self.ref.copy()
            for j in (0,1):
                for col in (0,1):
                    self.ref[12:15,3*j+col]*=profile[2*j+col]
                self.ref[8:15,3*j+2]*=profile[4+j]
            self.model_c[2][0]*=profile[6]
            self.model_c[2][7:9,9]+=profile[7]
            self.model_c[2][0,0]+=profile[8]

    def decide(self,name,x):
        x=list(map(float,x))
        if self.explore is not None:
            q=self.explore(name,x,self.tick,len(self.events))
        elif self.arm=='rule':
            w,h,d,t=self.vista['rule']
            q=float((x[6]>h or x[7]>d) and x[12]>w)-.5 if name=='stop' else t-x[21]
        elif self.arm=='always_early' and name=='jump':
            q=1.
        elif (self.arm=='no_brake' and name=='stop') or (self.arm=='no_timing' and name=='jump'):
            q=-1.
        else:
            key=name
            if self.arm in ('no_space','no_reach','snapshot','direct_q','short'):
                key+='_'+self.arm
            q=predict(self.heads[key],np.asarray(x))
        # Do not persist each decision vector in the release results.
        if not self.choices or self.choices[-1][1]!=name or q>0 or self.tick-self.choices[-1][0]>=6:
            self.choices.append([self.tick,name,round(q,5),round(x[12],3),round(x[18],4),round(x[21],4)])
        return q

    def optics(self,view,pos,yaw):
        z=super().optics(view,pos,yaw)
        f=self.phase
        k=self.tick+1
        b=self.beams
        if b and k-b[-1][0]>12:b=[]
        if view and (f<0 or f>=21) and .95<view['distance']<3.62:
            x=pos+view['front']*math.cos(yaw)
            if b and abs(b[-1][1]-x)>.18:b=[]
            w=view['width']
            y=view['lateral']
            # Intersection with each wheel corridor. A cropped return is a
            # lower bound on occupied span, not evidence of clear space.
            def overlap(c):
                c-=view['front']*math.tan(yaw)
                return max(0.,min(y+w/2,c+.065)-max(y-w/2,c-.065))/.13
            b=(b+[(k,x,view['height'],view['depth'],float(view['landing']=='clear'),
                   w,y,float(view['clipped']),overlap(.2),overlap(-.2))])[-12:]
        self.beams=b
        self.signal=0.
        self.features=None
        if not b or self.reason:return z
        t,x,h,d,clear,w,y,c,l,r=b[-1]
        age=.02*(k-t)
        dv=clip((x-b[0][1])/(.02*max(1,t-b[0][0])),.85)
        front=x-pos+age*dv
        v,pitch,rate,up=self.packet
        after=bool(self.events)
        stop=sum(p*q for p,q in zip(self.vista['reach'],basis(v,after,pitch,rate)))
        margin=front-.46-stop-.12*v+min(0.,dv)*.6
        recent=b[-4:]
        def mean(j):return sum(a[j] for a in recent)/len(recent)
        self.features=[v,self.goal,float(after),pitch,rate,yaw,h,d,clear,mean(2),mean(3),dv,
                       w,y,c,l,r,mean(5),margin,stop,front,0.,0.,0.,0.,0.,age,len(b)]
        if len(b)>=2 and (self.start is None or f>=41) and front<=2.8:
            self.signal=self.decide('stop',self.features)
            if self.signal>0.:self.reason='forecast'
        return z

    def horizon(self,v):
        ref=super().horizon(v)
        if self.features is None or not self.verified or self.reason:return ref
        dx=self.motion(0)-self.position
        trigger=max(1.08,v*ref+.008*self.g[2])
        spare=dx-trigger
        future=self.motion(.02)-self.position-.02*v-trigger
        if (0.<spare<=.085 and future>=-.045 and abs(v-self.goal)<=.105
            and self.packet[3]>=.997 and abs(self.features[5])<=.045):
            x=self.features.copy()
            x[21:26]=[spare,future,self.velocity,self.acc,self.relief]
            if self.decide('jump',x)>0:
                self.advance_m=spare
                return (dx+.00001-.008*self.g[2])/v
        return ref

    def update(self,view,pos,v,rot,gyro,q,rate):
        self.packet=(float(v),float(-rot[6]),float(gyro[1]),float(rot[8]))
        self.advance_m=0.
        cmd=super().update(view,pos,v,rot,gyro,q,rate)
        if self.start==self.tick:self.beams=[]
        e=self.effects[-1]
        e['q'][1]=self.signal
        e['lead']=self.advance_m/max(.1,v)
        return cmd
