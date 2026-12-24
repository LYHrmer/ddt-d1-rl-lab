"""Seeded pedestrian traffic. Keep geometry and update order in sync with nav_people.js."""
from math import atan2, hypot

from .nav_carts import check_seed


MODES = ('walk','group','blind','social','rush','dense','peak','rear')
COUNTS = dict(zip(MODES,(2,4,1,2,5,8,12,13)))
PILLAR = ('blind','rush','peak','rear')
RADIUS, HZ = .22, .85
DT = .002


class Person:
    """Walk a polyline with timed waits. Reactive walkers also see D1's motion."""
    def __init__(self,x,y,speed,delay,goals,reaction=''):
        self.x,self.y,self.speed,self.delay = x,y,speed,delay
        self.goals,self.reaction = list(goals),reaction
        self.heading = atan2(goals[0][1]-y,goals[0][0]-x) if goals else atan2(-y,-1.)
        self.vx = self.vy = self.bend = self.sidestep = 0.
        self.yielding = False
        self.pace = 1.

    def respond(self,q,v,ux,uy):
        # Predict closest approach from relative positions and velocities.
        x,y = self.x-float(q[0]),self.y-float(q[1])
        a,b = ux*self.speed-float(v[0]),uy*self.speed-float(v[1])
        tau = min(1.85,max(0.,-(x*a+y*b)/max(.01,a*a+b*b)))
        conflict = hypot(x+a*tau,y+b*tau)<1.32
        if self.reaction=='pass':
            # Commit to one side until the robot passes, then return gradually.
            if not self.bend and conflict and x>0:
                self.bend = 1.55 if y+b*tau>=0 else -1.55
            if x<-.65:
                self.bend = 0.
            self.yielding = bool(self.bend)
        else:
            # First clear the other footpath, then yield before the crossing.
            self.yielding = len(self.goals)==3 and .78<abs(self.y)<1.10 and conflict and x>-.45

    def advance(self,tick,q,v):
        self.vx = self.vy = 0.
        if not self.goals or tick*DT<=self.delay:
            self.yielding = False
            return
        gx,gy,dwell = self.goals[0]
        dx,dy = gx-self.x,gy-self.y+self.sidestep
        distance = hypot(dx,dy)
        ux,uy = dx/distance,dy/distance
        if self.reaction and tick%10==1:
            self.respond(q,v,ux,uy)
        step = 0.
        if self.reaction=='pass':
            step = max(-1.08,min(1.08,2.4*(self.bend-self.sidestep)))
            self.sidestep += step*DT
        if self.reaction=='wait':
            self.pace = max(0.,self.pace-4*DT) if self.yielding else min(1.,self.pace+2.5*DT)
        speed = min(self.speed*self.pace,distance/DT)
        self.vx,self.vy = ux*speed,uy*speed+step
        if speed or step:
            self.heading = atan2(self.vy,self.vx)
        self.x += self.vx*DT
        self.y += self.vy*DT
        if distance<=self.speed*self.pace*DT+1e-12:
            self.goals.pop(0)
            self.delay = tick*DT+dwell

    def snapshot(self,t):
        return dict(kind='person',x=self.x,y=self.y,z=HZ,hx=RADIUS,hy=RADIUS,hz=HZ,
                    vx=self.vx,vy=self.vy,heading=self.heading,
                    interactive=bool(self.reaction),yielding=self.yielding)


def generate(mode,seed,react=True):
    check_seed(seed)
    state = ((seed+1)*2654435761)&0xffffffff

    def sample(lo,hi):
        nonlocal state
        state = (1664525*state+1013904223)&0xffffffff
        return lo+(hi-lo)*(state/4294967296)

    side = 1 if sample(0,1)>.5 else -1
    people = []

    def crossing(x,y,speed,delay):
        people.append(Person(x,y,speed,delay,[(x,-2.7 if y>0 else 2.7,0.)]))

    if mode=='walk':
        crossing(sample(2.,2.4),side*sample(2.35,2.85),sample(.68,1.28),sample(0,.6))
        crossing(sample(3.36,3.8),-side*sample(2.35,2.85),sample(.68,1.28),sample(1.45,2.2))
    if mode in ('blind','rush'):
        crossing(sample(2.62,2.75),side*2.65,sample(1.05,1.45),sample(.9,1.6))
    if mode in ('group','rush'):
        # Three companions halt as a triangle. Maintain their spacing even
        # while crossing the path and waiting in the middle.
        rush = mode=='rush'
        center = sample(3.5,3.53) if rush else sample(2.63,2.79)
        s = -side if rush else side
        speed = sample(.68,1.03)
        delay = sample(1.65,2.25) if rush else sample(0,.65)
        dwell = sample(.6,1.5) if rush else sample(1.1,2.2)
        for dx,dy in ((-.26,0.),(.26,0.),(0.,.58)):
            x = center+dx
            people.append(Person(x,s*(2.24+dy),speed,delay,[
                (x,s*(dy-.18),dwell),(x,s*(dy-2.74),0.)]))
        if rush:
            people.append(Person(2.55,-side*2.,sample(.84,1.12),sample(.14,.54),
                                 [(1.62,0.,0.),(.62,side*.5,0.),(.2,side*2.25,0.)],
                                 'wait' if react else ''))
        else:
            people.append(Person(sample(3.69,3.8),side*sample(.4,.6),0.,0.,[]))
    if mode=='social':
        y = sample(-.22,.22)
        people.append(Person(4.6,y,sample(.65,.95),0.,[(-2.8,y,0.)],'pass' if react else ''))
        crossing(sample(3.54,3.78),side*2.65,sample(.76,1.15),sample(2.52,2.97))
    def file(x,s,n,lead,speed,delay,dwell):
        # Colleagues cross together, keeping their spacing through the stop.
        # Each stream occupies a separate lane all the way to its exit.
        for i in range(n):
            offset = i*.56
            people.append(Person(x,s*(lead+offset),speed,delay,[
                (x,s*(offset-.24),dwell),(x,s*(offset-2.86),0.)]))

    if mode=='dense':
        # Opposing waves of four. The lanes start at different times, with
        # two people abreast followed by another pair.
        for k,s in enumerate((side,-side)):
            delay = sample(2.45,3.4) if k else sample(0,.42)
            for lane in range(2):
                x = (3.1 if k else 1.78)+.59*lane+sample(-.04,.04)
                file(x,s,2,sample(1.65,1.96),sample(1.,1.36),delay+sample(0,.18),sample(.08,.45))
    if mode in ('peak','rear'):
        # The first stream is occluded by the column. Staggered counterflows
        # cross beyond it, with a reactive shortcut in the foreground.
        file(sample(2.65,2.70),side,3,sample(1.42,1.72),sample(1.06,1.32),
             sample(.55,1.),sample(.08,.3))
        file(sample(3.20,3.25),-side,4,sample(1.05,1.22),sample(.95,1.23),
             sample(1.55,2.2),sample(.24,.6))
        file(sample(3.74,3.79),side,4,sample(1.05,1.22),sample(1.,1.3),
             sample(3.2,4.),sample(.12,.4))
        people.append(Person(2.15,-side*2.,sample(.84,1.12),sample(.14,.54),
                             [(1.62,0.,0.),(.62,side*.5,0.),(.2,side*2.25,0.)],
                             'wait' if react else ''))
        if mode=='rear':
            # Preserve all twelve peak walkers. The extra pedestrian crosses
            # the retreat lane on a fixed schedule, independent of D1's pose.
            x,speed = sample(-1.40,-1.25),sample(.84,1.20)
            middle = sample(3.4,4.3)
            crossing(x,2.62 if sample(0,1)>.5 else -2.62,speed,middle-2.62/speed)
    return side,people


def position(data,people,tick):
    q,v = data.qpos,data.qvel
    for i,p in enumerate(people):
        if tick:
            p.advance(tick,q,v)
        data.mocap_pos[i] = (p.x,p.y,HZ)
