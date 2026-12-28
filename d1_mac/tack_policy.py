"""Tack: camera re-observation between side selection and longitudinal braking."""
import math,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .reef_policy import Reef,GRID,T_BODY_CAMERA,_expose
from .sail_policy import Sail
ROOT=Path(__file__).parent/'results/tack'
# outer allowance, advance past rear, braking speed, return speed, entry lead
ACTIONS=((.322,.303,.058,.148,.68),(.313,.383,.093,.154,.65),
         (.317,.465,.136,.157,.63),(.327,.401,.192,.206,.65),
         (.297,.346,.113,.202,.70),(.304,.350,.232,.244,.64),
         (.326,.369,.049,.158,.68))


def observe(p):
    cam=p.d.body('d435')
    rot=cam.xmat.reshape(3,3)
    depth=_expose(p,cam.xpos,rot,GRID)
    body=p.d.xmat[p.b].reshape(3,3)
    yaw=math.atan2(body[1,0],body[0,0])
    c,s=math.cos(yaw),math.sin(yaw)
    level=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    return (level@body@T_BODY_CAMERA+np.einsum('...j,kj->...k',GRID,level@rot)*depth[...,None]).reshape(-1,3)


def perceive(cloud,dx,dy):
    x,y,h=cloud.T
    u,v=x-dx,y-dy
    core=(np.abs(v)<.30)&(h>-.235)&(u>.34)&(u<1.26)
    t=float(u[core].min(initial=1.26))
    out=[0. if t==1.26 else round(t,3)]
    for sign in (1,-1):
        lane=v*sign
        hit=(h>-.045)&(u>.41)&(u<2.72)&(lane>.34)&(lane<2.54)
        out.extend([round(float(u[hit].min(initial=2.72)),3),round(float(lane[hit].min(initial=2.54)),3)])
    return out


def update(pre,now,side):
    i=1+2*side
    return [now[0] or pre[0],*[min(pre[j],now[j]) for j in (i,i+1)]]


@lru_cache(None)
def weights():
    return json.loads((ROOT/'policy.json').read_text())


def state(obs,scan,side,dx,pos,speed,vy,yaw):
    sign=1-2*side
    tail,x,y=scan
    rear=max(obs[1]/2,tail+.16 if tail else 0)
    edge=obs[2]/2
    return [rear,x,y,edge,sign*obs[4],obs[6],dx,sign*pos-edge,sign*vy,sign*yaw,speed,obs[1]]


class Tack(Reef):
    def __init__(self,variant='tack',forced=None):
        super().__init__(variant=variant)
        self.forced=forced
        self.turning=False
        self.joint=False

    def measure(self,p,c,velocity,rot):
        super().measure(p,c,velocity,rot)
        if c.ticks==21 and not c.skill and c.view:
            self.pre=perceive(observe(p),c.view['distance'],c.view['lateral'])
        elif self.bypass and self.joint and not self.turning:
            dist=float(self.bypass[0]-c.odom[0])
            if dist<=1.25:
                self.now=perceive(observe(p),dist,self.centre_y-float(c.odom[1]))

    def choose(self,o):
        a=Sail.choose(self,o)
        self.joint=a>=3 and self.pre[1]<2.72 and self.pre[3]<2.72
        self.turning=False
        self.config=None
        if self.joint:
            side=self.forced[0] if self.forced else direction(o,self.pre,self.mode_name)
            return 3+side
        return a

    def control(self,c,x,y,r,speed,travel):
        n=len(self.events)
        request=super().control(c,x,y,r,speed,travel)
        if len(self.events)>n:
            e=self.events[-1]
            e.update(pre=self.pre,joint=self.joint)
            if self.joint:
                self.centre_y=float(travel[1])+e['obs'][4]
                self.now=self.pre
                self.age=0
        return request

    def arbitrate(self,c,plan,x,y,r,speed):
        if not(self.joint and self.bypass and c and x>0 and not y and not r):
            return super().arbitrate(c,plan,x,y,r,speed)
        centre=self.bypass[0]
        d=float(centre-c.odom[0])
        pos=float(c.odom[1])
        e=self.events[-1]
        o=e['obs']
        side=e['a']-3
        sign=1-2*side
        if d<=1.25 and not self.turning:
            scan=update(self.pre,self.pre if self.mode_name in ('stale','open') else self.now,side)
            z=state(o,scan,side,d,pos-self.centre_y,speed,self.vy,self.yaw)
            k=self.forced[1] if self.forced else option(z,self.mode_name,o,self.pre,side)
            a,g,v,b,lead=ACTIONS[k]
            e.update(mid=self.now,z=z,k=k,amplitude=a,gate=z[0]+g,brake=v,cruise=b,at=self.age,
                     correction=round(scan[1]-self.pre[1+side*2],4),braking=0)
            self.turning=True
        self.age+=1
        self.active('avoid')
        if not self.turning:
            gap=self.centre_y+sign*(o[2]/2+.32)-pos
            return min(x,.7,max(.10,(d-.56)*.16/max(.05,abs(gap)))),sign*.18,0.
        a,g,v,b,lead=ACTIONS[e['k']]
        gap=self.centre_y+sign*(o[2]/2+a)-pos
        left=d+e['gate']
        if left>=0:
            vx=min(.70,x)
            if d>.40 and abs(gap)>.055:
                vx=min(vx,max(.082,(d-lead)*.17/abs(gap)))
            if self.mode_name!='coast':
                cap=v+2.6*max(0.,left-.125)
                if cap<vx:e['braking']+=1
                vx=min(vx,cap)
            return vx,max(-.18,min(.18,gap*1.72)) if abs(gap)>.012 else 0.,0.
        if abs(pos)<.032:
            self.bypass=None
            return x,y,r
        if 'return' not in e:
            e.update(tail=[abs(pos),self.yaw,self.vy,speed],**{'return':b},switch=self.age)
        # Hold the brake for the first portion of the lateral return.
        vx=v if abs(pos)>max(.32,abs(e['tail'][0])-.53) else b
        # Leave time to centre the camera before the next detection window.
        vx=min(vx,max(.078,.078+(2.08+d)*.84))
        return min(x,vx),max(-.18,min(.18,-pos*1.55)),0.


def initial(o,pre,i):
    return state(o,update(pre,pre,i),i,1.25,o[23]-(o[23]+o[4]),o[6],o[25],o[24])


def envelope(z,k,rate=.17,lead=.025,radius=.0):
    rear,x,y,edge=z[:4]
    a,g,v,b,_=ACTIONS[k]
    gaps=[]
    for front,half in ((.415,.063),(.285,.245),(.145,.26)):
        margin=y-edge-a-half-radius
        gaps.append(margin+max(0.,x-rear-g-front-lead)*rate/v)
    return gaps


def encode(z,k,mid):
    rear,x,y,edge,off,speed,dx,lateral,vy,yaw,vx,depth=z
    a,g,v,b,lead=ACTIONS[k]
    def bound(d):
        return min(2.,max(-2.,d))
    clear=envelope(z,k)
    base=[bound(min(clear)*6),*[bound(d*5) for d in clear],
          bound((x-rear-.96)*2),bound((y-edge-.55)*3),
          (rear-.5)*1.5,(edge-.67)*4,off*11,(speed-.6)*3,
          depth*3,(a-.315)*38,(g-.38)*10,(v-.14)*8,(b-.18)*12]
    return base+([bound(lateral*6),bound(vy*1.5),bound(yaw*24),bound((vx-.31)*6)] if mid else [])


def geometric(z,k,p):
    rate,lead,radius,cap,slow,bias,turn,width=p
    a,g,v,b,_=ACTIONS[k]
    clearance=min(envelope(z,k,rate,lead,radius))
    return min(cap,clearance)+slow*(v+.6*b)-bias*z[4]-turn*g-width*a


def bids(z,mid,net):
    model=net['mid' if mid else 'first']
    feats=np.array([encode(z,k,mid) for k in range(len(ACTIONS))])
    h=np.tanh(np.einsum('ki,mhi->mkh',feats,model['w'])+np.array(model['b'])[:,None,:])
    out=np.einsum('mkh,moh->mko',h,model['out'])+np.array(model['bias'])[:,None,:]
    p=1/(1+np.exp(-np.clip(out[:,:,0],-45,45)))
    return p.mean(0),p.std(0),np.clip(out[:,:,1],-2,2).mean(0)


def utility(result,params,mode):
    prob,spread,cost=result
    risk,price=params
    return prob-risk*spread-(0 if mode=='safe' else price)*cost


def direction(o,pre,mode):
    net=weights()
    pair=[initial(o,pre,i) for i in (0,1)]
    if mode in ('rule','matched'):
        scores=[max(geometric(z,k,net['rule']) for k in range(len(ACTIONS))) for z in pair]
    else:
        scores=[float(max(utility(bids(z,False,net),net['params'],mode))) for z in pair]
    return int(scores[1]>scores[0])


def option(z,mode,o,pre,side):
    net=weights()
    if mode in ('rule','matched'):
        return max(range(len(ACTIONS)),key=lambda k:geometric(z,k,net['rule']))
    if mode=='open':
        return int(utility(bids(initial(o,pre,side),False,net),net['params'],mode).argmax())
    if mode=='crawl':
        return 6
    if mode=='fixed':
        return net['constant']
    return int(utility(bids(z,True,net),net['params'],mode).argmax())
