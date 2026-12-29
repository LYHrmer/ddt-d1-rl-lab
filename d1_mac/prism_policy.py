"""Action-conditioned planner. Only optical and proprioceptive information."""
import math
import numpy as np
from .prism_value import unpack,decide
from .vault_policy import Vault,clip,features

# Change in load duration, acceleration, first tuck, thigh sweep,
# extension delay, landing flexion, rolling speed trim. Independent axle pairs.
OPTIONS=[
 (0,0,0,0,0,0,0,0,0,0,0),
 (-2,0,0,0,0,0,0,0,0,0,-8),
 (-1,1,1,0,0,0,-.4,0,.3,.3,-8),
 (-1,-1,1,0,0,-.2,0,-.4,.3,.3,-8),
 (0,0,0,0,0,0,0,0,0,0,-10),
 (0,0,0,0,0,-.3,0,-.4,.7,.6,-8),
 (1,0,0,1,0,-.25,0,-.7,.4,.3,-8),
 (2,0,0,0,0,0,0,0,0,0,-8),
 (2,1,1,1,0,.12,-.3,0,.3,.3,-6),
 (3,-1,1,1,0,.2,0,-.5,.4,.3,-8),
]


class Prism(Vault):
    def __init__(self,net,goal,mode='prism'):
        super().__init__(net,goal,'vault')
        self.model=net['prism']
        self.models=unpack(self.model) if mode not in ('fixed','rule','constant') else None
        self.variant=mode
        self.pick=0
        self.edges=[]
        self.neutral=self.compression

    def observe(self,view,pos,v,yaw,up):
        if view and .63<view['front']<3.55 and .025<=view['height']<=.135:
            x=pos+view['front']*math.cos(yaw)
            if self.edges and (self.tick-self.edges[-1][0]>12 or abs(x-self.edges[-1][1])>.19):
                self.edges=[]
            self.edges=(self.edges+[(self.tick,x)])[-20:]
        super().observe(view,pos,v,yaw,up)

    def inputs(self,pos,v):
        z=features(self,pos,v)
        e=self.events[-1]
        elapsed=(self.tick-self.start)*.02
        z.extend([self.phase*.14,(e['dist']-.6*self.goal)*5,(e['plan']-.60*self.goal)*6,
                  (pos-self.origin-elapsed*self.goal)*20,self.memory[3],*self.proprio])
        # Three scales of edge speed and two estimates of local curvature.
        # The front wall is less sensitive to depth-dependent top-edge aliasing.
        hist=self.edges or self.track
        k,x=hist[-1]
        slopes=[]
        for lag in (6,12,21,30,42,54):
            j,y=min(hist,key=lambda r:abs(r[0]-k+lag))
            slopes.append(clip((x-y)/(.02*max(1,k-j)),1.))
        z.extend([min(1.,(self.tick-k)*.1),(k-hist[0][0])/54,*slopes,
                  (slopes[0]-slopes[2])*3,(slopes[1]-slopes[4])*3,
                  (slopes[0]-2*slopes[2]+slopes[4])*5])
        return list(map(float,z))

    def choose(self,pos,v):
        super().choose(pos,v)
        if self.start is None:return
        age=self.tick-self.start
        if age==0:self.pick=0
        if age in (0,8):
            e=self.events[-1]
            x=self.inputs(pos,v)
            if self.variant=='fixed':dec=dict(index=int(self.model),x=x)
            elif age and self.variant=='no_refresh':dec=e['early']
            else:dec=decide(self.model,self.models,x,self.variant)
            e['early' if age==0 else 'decision']=dec
            if age:self.pick=dec['index']
        z=OPTIONS[self.pick]
        self.compression=self.neutral+z[0]/.22
        self.u[2:8]+=z[2:8]
        self.u[10:12]+=z[8:10]

    def update(self,view,pos,v,rot,gyro,q,rate):
        self.proprio=[-rot[6]*20,gyro[1]*.5,(q[2]-q[10])*12,(rate[2]+rate[10])*.25,
                      (rate[3]+rate[11]-27.58*self.goal)*.25]
        a,legs,steer=super().update(view,pos,v,rot,gyro,q,rate)
        f=self.phase
        if self.veto or f<0 or not self.pick:return a,legs,steer
        drive,trim=OPTIONS[self.pick][1],OPTIONS[self.pick][-1]
        if drive<0 and 17.6<=f<19:
            legs[:2,2]-=.36
        if drive>0:
            if 8<=f<13:
                legs[:,2]-=.035
                legs[:,1]+=.016
            if 13<=f<15:
                legs[:,2]+=.08*drive
                legs[:,1]-=.017*drive
        if 19<=f<32 and trim:
            a[2::3]+=trim
        return a,legs,steer
