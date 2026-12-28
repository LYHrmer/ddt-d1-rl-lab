"""Sensor-only actor. World, score and simulator objects never enter this module."""
import math,json
import numpy as np
from pathlib import Path

ROOT=Path(__file__).parent/'results/pulse'
# Local temporal receptive fields. Outputs are front/rear thigh, knee, wheel.
EDGES=(0,2,4,6,8,13,14,15,19,20,21,22,31,32,35,41,46)
B=len(EDGES)
SCALE=np.array([.034,.054,2.,.034,.054,2.])
FEAT=11
SIZE=3+B*6+FEAT*6+4


def initial():
    # Warm start from the old slow motor demonstration only at training time.
    from .jump_motor import power_weights
    demo=power_weights()['frames']
    mean=np.array([[demo[i][j] if j else (demo[i][0]-.90)*20 for j in (1,2,0,5,6,0)] for i in EDGES])
    return np.r_[0.,0.,0.,(mean/SCALE).ravel(),np.zeros(FEAT*6+4)]


class Actor:
    def __init__(self,w,goal,mode='pulse'):
        self.w=np.asarray(w)
        self.fk=np.array(json.loads((ROOT/'kinematics.json').read_text()))
        self.ref=self.w[3:3+B*6].reshape(B,6)
        self.W=self.w[3+B*6:-4].reshape(FEAT,6)
        self.goal=goal
        self.mode=mode
        self.tick=0
        self.reset()

    def reset(self):
        self.start=None
        self.seen=[]
        self.verified=False
        self.veto=False

    def horizon(self,v):
        return .57+.045*self.w[0]+.05*self.w[1]*(v-2.1)+.018*self.w[2]*self.relief

    def update(self,view,pos,v,rot,gyro,q,rate):
        self.tick+=1
        yaw=math.atan2(rot[3],rot[0])
        roll=math.atan2(rot[7],rot[8])
        pitch=math.asin(max(-1.,min(1.,-rot[6])))
        self.phase=-1
        if self.start is None and view and .96<view['distance']<2.8:
            x=view['distance']*math.cos(yaw)+pos
            if view['landing']!='clear' or not .025<=view['height']<=.135 or view['depth']>.19:
                if view['distance']<1.7:
                    self.veto=True
            else:
                if self.seen and abs(self.seen[-1][0]-x)>.04:
                    self.veto=True
                self.seen.append([x,view['height'],view['depth']])
                self.seen=self.seen[-5:]
                if len(self.seen)>=3:
                    self.centre,h,d=np.median(self.seen,axis=0)
                    self.relief=min(1.,max(-1.,(h-.095)*20+(d-.05)*4))
                    if view['distance']<=1.62 and abs(h-view['height'])<.015 and abs(d-view['depth'])<.035:
                        self.verified=True
        if self.start is None and len(self.seen)>=5:
            dx=self.centre-pos
            if dx<=max(1.08,v*self.horizon(v)):
                if (not self.verified or dx<max(1.08,v*self.horizon(v))-.047
                    or abs(v-self.goal)>.105 or rot[8]<.997 or abs(yaw)>.045):
                    self.veto=True
                else:
                    self.start=self.tick
        if self.start is not None:
            self.phase=self.tick-self.start
            if self.phase>=50:
                self.reset()
                self.phase=-1
        steering=np.clip(-12*yaw-1.4*gyro[2],-2.,2.)
        cruise=13.79*self.goal+.4
        if self.veto:
            return np.zeros(6),np.zeros((4,3)),0.
        f=self.phase
        rel=self.fk[:,0]+self.fk[:,1:]@q
        self.com=rot.reshape(3,3)@rel
        if f<0:
            aim=min(self.goal,self.tick*.060)
            u=13.79*aim+.4+min(2.,max(-2.,(aim-v)*6))
            return np.array([0.,0.,u,0.,0.,u]),np.zeros((4,3)),steering
        # Signed fore-aft weight shift through paired leg extension and sweep.
        # Encoders give relative front/rear leg flexion without contact labels.
        bend=(q[2]+q[6]-q[10]-q[14])*.5
        spin=(rate[3]+rate[7]-rate[11]-rate[15])*.5
        z=np.clip([pitch*12,gyro[1]*.32,(self.goal-v)*4,bend*6,spin*.12,
                   self.relief,(self.goal-2.1)*4,roll*16,gyro[0]*.4,self.com[0]*12,self.com[1]*15],-1.5,1.5)
        if self.mode=='no_com':z[9:]=0
        if self.mode=='blind':
            z[:]=0
        i=np.searchsorted(EDGES,f,side='right')-1
        a=(self.ref[i]+z@self.W)*SCALE
        if self.mode=='no_wheel':
            a[[2,5]]=0.
        a[[2,5]]+=cruise
        hip=self.w[-4]*z[7]*.028+self.w[-3]*z[8]*.022
        lateral=self.w[-2]*z[7]*.042+self.w[-1]*z[8]*.031
        legs=np.array([[hip,a[j],a[j+1]+sign*lateral] for j in (0,3) for sign in (-1,1)])
        return a,legs,steering
