"""Reef: shared, action-conditioned corridor value for bilateral wall returns."""
import math,json
from functools import lru_cache
import numpy as np
from .sail_policy import Sail,ROOT as PREVIOUS
from .arc_policy import GRID,_expose,T_BODY_CAMERA
ROOT=PREVIOUS.parent/'reef'

# Side clearance beyond optical width, turn after the visible end, return speed
PROFILES=tuple((a,g,v) for a in (.37,.46) for g in (.46,.61) for v in (.064,.195))


def walls(p,v):
    cam=p.d.body('d435')
    rot=cam.xmat.reshape(3,3)
    depths=_expose(p,cam.xpos,rot,GRID)
    body=p.d.xmat[p.b].reshape(3,3)
    yaw=math.atan2(body[1,0],body[0,0])
    c,s=math.cos(yaw),math.sin(yaw)
    level=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    cloud=level@body@T_BODY_CAMERA+np.einsum('...j,kj->...k',GRID,level@rot)*depths[...,None]
    x,y,h=cloud.reshape(-1,3).T
    dx=x-v['distance']
    out=[]
    for side in (1,-1):
        lane=side*(y-v['lateral'])
        hit=(h>-.095)&(dx>-.6)&(dx<2.71)&(lane>.36)&(lane<2.55)
        out.extend([round(float(dx[hit].min(initial=2.71)),3),round(float(lane[hit].min(initial=2.55)),3)])
    return out


def gate(o,s,profile):
    return max(o[1]/2,s[0]+.16 if s[0] else 0)+PROFILES[profile][1]


class Reef(Sail):
    def __init__(self,forced=None,variant='reef'):
        super().__init__('rule' if variant=='rule' else 'sail')
        self.branch=forced
        self.mode_name=variant
        self.config=None

    def measure(self,p,c,velocity,rot):
        super().measure(p,c,velocity,rot)
        if c.ticks==21 and not c.skill and c.view:
            self.wall=walls(p,c.view)

    def choose(self,obs):
        a=super().choose(obs)
        self.config=None
        if self.branch is not None and len(self.events)==self.branch[0]:
            _,a,self.config=self.branch
        elif self.branch is None and a>=3 and self.wall[0]<2.71 and self.wall[2]<2.71:
            a,self.config=plan(obs,self.sweep,self.wall,self.mode_name,weights())
        return a

    def control(self,c,x,y,r,speed,travel):
        n=len(self.events)
        request=super().control(c,x,y,r,speed,travel)
        if len(self.events)>n:
            e=self.events[-1]
            e.update(wall=self.wall,profile=self.config)
            if self.config is not None:
                centre,target,_=self.bypass
                target+=(1 if e['a']==3 else -1)*(PROFILES[self.config][0]-.63)
                e['gate']=gate(e['obs'],self.sweep,self.config)
                self.bypass=(centre,target,2*(e['gate']-.86))
        return request

    def arbitrate(self,c,plan,x,y,r,speed):
        if self.bypass and c and self.config is not None and x>0 and not y and not r:
            e=self.events[-1]
            remaining=self.bypass[0]+e['gate']-c.odom[0]
            pos=float(c.odom[1])
            cruise=PROFILES[self.config][2]
            if remaining<0 and abs(pos)>=.032:
                if 'return' not in e:
                    e.update(tail=[abs(pos),self.yaw,self.vy,speed],**{'return':cruise})
                self.active('avoid')
                return min(x,cruise),max(-.18,min(.18,-pos*1.35)),0.
            if remaining>=0:
                x=min(x,max(cruise,cruise+2.2*(remaining-.115)))
        return super().arbitrate(c,plan,x,y,r,speed)


@lru_cache(None)
def weights():
    data=json.loads((ROOT/'policy.json').read_text())
    if data['profiles']!=list(map(list,PROFILES)):
        raise ValueError('Unexpected profile order')
    return data


def inputs(o,s,w,side,k):
    """Relative to the optical rail. Project three longitudinal body stations."""
    x,y=w[2*side:2*side+2]
    a,g,v=PROFILES[k]
    length=gate(o,s,k)
    side_y=o[4]*(1-2*side)
    half=o[2]/2
    head=x-length
    residual=y-half-a
    def station(distance,radius):
        clearance=residual-radius+max(0.,head-distance)*.17/v
        return max(-2.,min(2.,clearance*5))
    return [station(.43,.07),station(.29,.22),station(.16,.255),
            max(-2.,min(2.,(head-.36)*2)),residual*2,(a-.415)*10,
            (g-.535)*6,(v-.13)*7,(half-.67)*3,side_y*10,
            s[0],o[1]*4,(o[6]-.6)*3]


def envelope(o,s,w,side,k,params):
    """Piecewise swept-body baseline. Same actions and observed high returns."""
    speed,lead,limit,bias,slow,wide,delay=params
    a,g,v=PROFILES[k]
    x,y=w[2*side:2*side+2]
    head=x-gate(o,s,k)
    margin=min(y-o[2]/2-a-rad+max(0.,head-dist-lead)*speed/v
               for dist,rad in ((.43,.07),(.29,.22),(.16,.255)))
    return min(limit,margin)-bias*o[4]*(1-2*side)-slow*(v<.1)-wide*(a>.4)-delay*(g>.5)


def predict(o,s,w,members):
    x=np.array([inputs(o,s,w,i,k) for i in range(2) for k in range(8)])
    h=np.tanh(np.einsum('af,mhf->mah',x,members['w'])+np.array(members['b'])[:,None,:])
    z=np.einsum('mah,moh->mao',h,members['out'])+np.array(members['bias'])[:,None,:]
    p=1/(1+np.exp(-np.clip(z[:,:,0],-50,50)))
    return p.mean(0),p.std(0),np.clip(z[:,:,1],-2,2).mean(0)


def plan(o,s,w,variant,net):
    if variant in ('rule','matched'):
        scores=[envelope(o,s,w,j//8,j%8,net['rule']) for j in range(16)]
    else:
        p,std,cost=predict(o,s,w,net['model'])
        risk,weight=net['choice']
        scores=p-risk*std-(0. if variant=='safety' else weight)*cost
        if variant in ('amplitude','gate','speed'):
            i=('amplitude','gate','speed').index(variant)
            for j in range(16):
                if PROFILES[j%8][i]!=PROFILES[net['constant']][i]:
                    scores[j]=-1e3
    j=int(np.argmax(scores))
    return j//8+3,j%8
