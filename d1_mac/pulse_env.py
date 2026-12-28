"""Full OEM D1, 2 ms substeps, unchanged inner servo and 20 ms action queue."""
import numpy as np
import math
from .pulse_course import build
from .drive_server import Session
from .jump_vision import jump_vision
from .pulse_policy import Actor,initial
from .p0_meter import LiveMeter,apply_domain


def create(row):
    s=Session('nav_hub',world=build(row),stair_policy='orbit')
    apply_domain(s.p,row['domain'])
    return s


def tick(s,a,cap=34):
    p=s.p
    p.scale[3::4]=cap
    bus=s.sensors
    rot=p.d.xmat[p.b]
    v=bus.forward_speed(rot.reshape(3,3))
    view=jump_vision(p,transverse=True) if a.start is None and a.tick%3==0 else None
    delta,legs,steer=a.update(view,float(bus.travel[0]),v,rot,p.d.qvel[3:6],p.d.qpos[7:23],p.d.qvel[6:22])
    fallen=p.advance(0.,delta,bus,steer=steer,leg_offsets=legs)
    bus.check_contacts(p)
    return ('collision' if bus.collision else 'fallen' if fallen else 'veto' if a.veto else None),v,view


def example(goal=2.1,x=3.25,h=.11,n=1):
    return dict(name='train_probe',sequence=[dict(x=x+3.7*i,y=0.,w=1.52,d=.04,h=h,block=0.) for i in range(n)],
                speed=goal,domain={})


if __name__=='__main__':
    import time
    for goal in (2.1,2.25,1.95):
        t=time.time()
        r=example(goal,n=3)
        s=create(r)
        p=s.p
        a=Actor(initial(),goal)
        for i in range(400):
            state,v,view=tick(s,a)
            if i%5==0 or state or a.phase==0:
                print(i,a.phase,*(round(float(j),3) for j in (p.d.qpos[0],p.d.qpos[2],p.pitch(),v,p.d.qvel[0],p.d.geom_xpos[p.w,2].min()-.087)),view and [view[k] for k in ('distance','height','depth','landing')],state)
            if state or p.d.qpos[0]>s.world.goal:break
        print(time.time()-t)
