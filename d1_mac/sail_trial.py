"""One uninterrupted dynamics rollout. Optical choices are the only policy inputs."""
import math
from .drive_server import Session
from .orbit_policy import Orbit
from .sail_world import build
from .p0_meter import LiveMeter,apply_domain
from .step_env import DT


def trial(row,actor,trace=None):
    world=build(row)
    s=Session('nav_hub',world=world,stair_policy='orbit')
    s.sense=actor if isinstance(actor,Orbit) else Orbit(actor)
    p=s.p
    apply_domain(p,row['domain'])
    s.sensors.energy=LiveMeter(p)
    if 'start' in row:
        import numpy as np
        import mujoco as mj
        y,yaw=row['start']
        p.d.qpos[1]+=y
        s.sensors.travel[1]+=y
        mj.mju_mulQuat(p.d.qpos[3:7], np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)]),p.d.qpos[3:7].copy())
        mj.mj_forward(p.m,p.d)
    if trace:
        trace(s,True)
    events=s.sense.events
    seq=row['sequence']
    state='timeout'
    last=len(events)
    peak=0.
    progress=0
    gate=0.
    # Clock and progress tests are used for early termination only.
    for i in range(1200*len(seq)+300):
        t=i*DT
        s.command(dict(speed=row['speed']),t)
        if getattr(s.sense,'stabilize',False) and s.sense.bypass:
            # IMU heading reference in the commanded, straight travel frame.
            s.actor.heading=0.
        s.step(t)
        if trace:
            trace(s,False)
        if len(events)>last:
            e=events[-1]
            e.update(t=t,x=float(p.d.qpos[0]),joules=s.sensors.energy.snapshot()['batteryJ'],
                     air=0,peak=0.,speed_error=0.,n=0)
            last=len(events)
        x,y=map(float,p.d.qpos[:2])
        angle=math.degrees(math.acos(min(1.,max(-1.,float(p.d.xmat[p.b,8])))))
        peak=max(peak,angle)
        if events:
            e=events[-1]
            e['peak']=max(e['peak'],angle)
            e['speed_error']+=abs(row['speed']-float(p.d.qvel[0]))
            e['n']+=1
            c=s.crossing
            if c and c.skill:
                e['executed']=c.skill
                if c.frame is not None and not p.d.ncon:
                    e['active_air']=e.get('active_air',0)+20
            if not p.d.ncon:
                e['air']+=20
        if s.terminal or (s.crossing and s.crossing.phase=='aborted'):
            state=s.terminal or 'veto'
            break
        if x>gate+.055:
            gate=x
            progress=i
        if i-progress>=125:
            state='stall'
            break
        if abs(y)>2.3:
            state='lateral'
            break
        if x>=world.goal:
            state='finish' if abs(y)<.29 else 'offset'
            break
    end=dict(t=(i+1)*DT,x=x,joules=s.sensors.energy.snapshot()['batteryJ'])
    for j,e in enumerate(events):
        nxt=events[j+1] if j+1<len(events) else end
        e.update(duration=nxt['t']-e['t'],travel=nxt['x']-e['x'],energy=nxt['joules']-e['joules'],
                 ok=j+1<len(events) or state=='finish')
        e['speed_error']/=max(1,e.pop('n'))
    return dict(name=row['name'],state=state,passed=state=='finish',end=end,y=y,peak=peak,
                yaw=math.atan2(p.d.xmat[p.b,3],p.d.xmat[p.b,0]),
                approaches=getattr(s.sense,'approaches',[]),events=events,options=[e['a'] for e in events])
