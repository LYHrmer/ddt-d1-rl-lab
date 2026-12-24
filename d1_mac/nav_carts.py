"""Repeatable kinematic carts, driven only by MuJoCo simulation time.
Keep in sync with nav_carts.js. Positions are in metres, velocities in m/s.
"""
from dataclasses import dataclass

MODES = ('cross','oncoming','pause','traffic')
DYNAMIC = (*MODES,'random')
HX, HY, HZ = .24, .24, .4


def check_seed(seed):
    if type(seed) is not int or not 0<=seed<=999999:
        raise ValueError('随机种子应为 0 至 999999 的整数')


@dataclass(frozen=True)
class Track:
    axis: str
    fixed: float
    start: float
    end: float
    speed: float
    delay: float = 0.
    pause: float = 0.

    def at(self,t):
        # Shuttle with a dwell at each end. Pause trials also wait at y=0.
        duration = abs(self.end-self.start)/self.speed+self.pause
        leg = duration+.85
        phase = max(0.,t-self.delay)%(2*leg)
        reverse = phase>=leg
        a,b = (self.end,self.start) if reverse else (self.start,self.end)
        sign = 1 if b>a else -1
        u = phase-leg if reverse else phase
        middle = abs(a)/self.speed
        if u>=duration:
            return b,0.,-sign
        if u>=middle+self.pause:
            u -= self.pause
        elif u>=middle:
            return 0.,0.,sign
        return a+sign*self.speed*u,sign*self.speed if t>self.delay else 0.,sign

    def snapshot(self,t):
        pos,v,direction = self.at(t)
        horizontal = self.axis=='x'
        return dict(kind='cart',axis=self.axis,direction=direction,
                    x=pos if horizontal else self.fixed,y=self.fixed if horizontal else pos,
                    z=HZ,hx=HX,hy=HY,hz=HZ,vx=v if horizontal else 0.,vy=0. if horizontal else v)


def generate(mode,seed):
    check_seed(seed)
    if mode not in DYNAMIC:
        return None,()
    state = ((seed+1)*2654435761)&0xffffffff

    def sample(lo,hi):
        nonlocal state
        state = (1664525*state+1013904223)&0xffffffff
        return lo+(hi-lo)*(state/4294967296)

    if mode=='random':
        # Fold in lower bits: adjacent seeds have correlated leading bits.
        word = int(sample(0,4294967296))
        mode = MODES[(word ^ (word>>15)) & 3]
    if mode=='oncoming':
        return mode,(Track('x',sample(-.28,.28),sample(4.2,4.54),-1.35,sample(.28,.45)),)
    side = 1 if sample(0,1)>.5 else -1
    if mode=='traffic':
        return mode,(
            Track('y',sample(1.95,2.13),side*sample(1.68,2.02),-side*2.54,sample(.62,.76)),
            Track('y',sample(3.61,3.83),-side*sample(1.8,2.35),side*2.54,
                  sample(.48,.67),sample(.95,1.8)))
    x,reach = sample(2.30,3.2),sample(1.72,2.4)
    speed = min(.76,max(.46,reach/(x/.8+sample(-.34,.54))))
    pause = sample(1.,2.) if mode=='pause' else 0.
    return mode,(Track('y',x,side*reach,-side*2.54,speed,0.,pause),)


def position(data,tracks,t):
    for i,track in enumerate(tracks):
        pos,_,_ = track.at(t)
        data.mocap_pos[i] = (pos,track.fixed,HZ) if track.axis=='x' else (track.fixed,pos,HZ)
