"""Short-range depth and inertial slalom demo; no scene labels in the planner."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .atec_bridge import T_BODY_CAMERA
from .d435 import install
from .elevation import PREVIEW_COLS,RAYS
from .mixed_scene import Course
from .step_env import DT,assets


def course(seed=0):
    """Physical obstacles and drawing data, isolated from the driver."""
    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('pos','0 0 -1')
    ET.SubElement(ET.SubElement(root,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
    assets._panel(world,'ground_0',0.,-3.,20.,0.,0.)
    rng = np.random.default_rng(seed)
    direction = 1 if seed%2==0 else -1
    def jitter(size):
        return float(rng.uniform(-size,size)) if seed else 0.
    boxes = []
    for i,centre in enumerate([2.05,4.95]):
        h = .25+jitter(.03)
        box = dict(x=centre+jitter(.16),y=direction*(.17+jitter(.045)),z=h,
                   hx=.145+jitter(.02),hy=.275+jitter(.025),hz=h)
        boxes.append(box)
        ET.SubElement(world,'geom',name=f'barrier_{i}',type='box',group='0',
                      pos='{x} {y} {z}'.format(**box),size='{hx} {hy} {hz}'.format(**box))
        direction *= -1
    install(root)
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    result = Course(model,[(-3.,0.),(20.,0.)],[],True)
    result.boxes = boxes
    return result


def clip(value,maximum):
    return max(-maximum,min(maximum,value))


class Obstacle:
    """Track tall returns in a local gravity-aligned frame with integrated IMU velocity."""
    def __init__(self):
        self.use_depth = True
        self.x = self.y = 0.
        self.tracks = []
        self.last = dict(vx=0.,vy=0.,yaw_rate=0.,detected=False)

    def step(self,depth,rot,velocity,speed):
        self.x += float(velocity[0])*DT
        self.y += float(velocity[1])*DT
        yaw = math.atan2(rot[1,0],rot[0,0])
        if self.use_depth and depth is not None:
            z = depth[:,PREVIEW_COLS]
            points = (T_BODY_CAMERA+RAYS[:,PREVIEW_COLS]*z[:,:,None]) @ rot.T
            x,y,h = points.transpose(2,0,1)
            use = (z>=.18)&(z<=5.)&(h>-.19)&(x>.48)&(x<3.25)
            self.observe(x[use],y[use])
        self.last = self.command(yaw,speed)
        return self.last

    def observe(self,x,y):
        # Capture a compact front face, retaining the near side when it
        # disappears from the camera. Ignore floor and isolated returns.
        if x.size<5:
            return
        near = float(x.min())
        mask = x<near+.045
        if mask.sum()<5:
            return
        front = self.x+near
        left,right = self.y+float(y[mask].max()),self.y+float(y[mask].min())
        centre = (left+right)/2.
        if not any(abs(t[0]-front)<.5 for t in self.tracks):
            self.tracks.append((front,-1 if centre>=0. else 1))
            self.tracks.sort()

    def command(self,yaw,speed):
        self.tracks = [t for t in self.tracks if t[0]+.84>self.x]
        if speed<=0.:
            return dict(vx=0.,vy=0.,yaw_rate=0.,detected=bool(self.tracks))
        target = self.tracks[0][1]*.675 if self.tracks else 0.
        error = target-self.y
        heading = clip(.60*error,.23)
        turn = clip((heading-yaw)*2.,.35)
        forward = min(float(speed),.48)
        if self.tracks:
            distance = self.tracks[0][0]-self.x
            if distance>.12 and abs(error)>.13:
                forward = min(forward,max(.14,(distance-.31)*.195/abs(error)))
        lateral = clip(.92*error,.235)-forward*math.sin(yaw)
        # A common quiet zone lets both controllers complete a side step
        # and resume rolling rather than continually correcting millimetres.
        return dict(vx=forward,vy=clip(lateral,.18) if abs(lateral)>=.08 else 0.,
                    yaw_rate=turn if abs(turn)>=.05 else 0.,detected=bool(self.tracks))


def run(seed=0,manual=False,callback=None,*,blind=False):
    """Both arms see the same speed request and closed-loop planner on the same world."""
    from .drive_server import Session
    session = Session('slalom',legacy=manual,layout=seed)
    if blind:
        # Exclude the initial settled exposures too. Retain identical IMU
        # history, previous zero controls and the physical collision boxes.
        session.obstacle.tracks.clear()
        session.obstacle.use_depth = False
    p,boxes = session.p,session.world.boxes
    m,d = p.m,p.d
    obstacles = [m.geom(f'barrier_{i}').id for i in range(len(boxes))]
    moving = [i for i in range(m.ngeom) if m.geom_bodyid[i] and m.geom_contype[i]]
    gaps = [math.inf]*len(boxes)
    crossing = [None]*len(boxes)
    hit = False
    peak_yaw = peak_roll = peak_y = combined = motion = 0.
    previous = None
    first = None
    if callback:
        callback(p,dict(vx=0.,vy=0.,yaw_rate=0.,detected=False),dict(hit=False))
    for tick in range(1500):
        now = tick*DT
        session.command(dict(speed=.6),now)
        session.step(now)
        cmd = session.obstacle.last
        if cmd['detected'] and first is None:
            first = now
        if abs(cmd['vy'])>.04 and abs(cmd['yaw_rate'])>.08 and cmd['vx']>.1:
            combined += DT
        hit |= bool(session.sensors.collision)
        x,y = map(float,d.qpos[:2])
        rot = d.xmat[p.b]
        yaw = math.atan2(rot[3],rot[0])
        peak_yaw = max(peak_yaw,abs(math.degrees(yaw)))
        # Body-frame motion from non-overlapping 200 ms observer windows.
        if (tick+1)%10==0:
            if previous is not None:
                x0,y0,a = previous
                angle = math.remainder(yaw-a,2.*math.pi)
                c,s = math.cos(a+.5*angle),math.sin(a+.5*angle)
                dx,dy = x-x0,y-y0
                span = 10*DT
                if c*dx+s*dy>.1*span and abs(c*dy-s*dx)>.04*span and abs(angle)>.08*span:
                    motion += span
            previous = (x,y,yaw)
        peak_roll = max(peak_roll,abs(math.degrees(math.atan2(rot[7],rot[8]))))
        peak_y = max(peak_y,abs(y))
        # Observer only: sample signed geom distances at 50 Hz. Collision
        # detection above uses all ten 2 ms contact samples per command.
        for j,b in enumerate(boxes):
            if abs(x-b['x'])<1.2:
                gap = min(mj.mj_geomDistance(m,d,i,obstacles[j],2.,None) for i in moving)
                gaps[j] = min(gaps[j],float(gap))
            if crossing[j] is None and x>=b['x']:
                crossing[j] = y
        if callback:
            callback(p,cmd,dict(hit=hit))
        if session.terminal or x>=6.2:
            break
    reached = bool(x>=6.2 and not hit and session.terminal in (None,'finish'))
    return dict(seed=seed,manual=manual,blind=blind,boxes=boxes,first_seen_s=first,elapsed_s=(tick+1)*DT,
                x_m=x,y_m=y,terminal=session.terminal or ('finish' if reached else 'timeout'),
                hit=hit,passed=reached,combined_request_s=round(combined,2),combined_motion_s=round(motion,2),peak_y_m=peak_y,
                peak_yaw_deg=peak_yaw,peak_roll_deg=peak_roll,crossing_y_m=crossing,
                min_gap_mm=[round(g*1000,3) if math.isfinite(g) else None for g in gaps])


HOLDOUT = tuple(range(15701,15717))


def paired(seed):
    return dict(learned=run(seed),manual=run(seed,True),blind=run(seed,blind=True))


def evaluate(path,jobs):
    from concurrent.futures import ProcessPoolExecutor
    from .d435_run import digest
    from .vector_policy import FILE
    checkpoint = digest(FILE)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        demo,*rows = pool.map(paired,(0,*HOLDOUT))
    if checkpoint!=digest(FILE):
        raise ValueError('Vector policy changed during the comparison')
    summary = {}
    for name in ('learned','manual','blind'):
        arm = [r[name] for r in rows]
        passed = [r for r in arm if r['passed']]
        gaps = [g for r in passed for g in r['min_gap_mm'] if g is not None]
        summary[name] = dict(trials=len(arm),passed=len(passed),collisions=sum(r['hit'] for r in arm),
                             timeouts=sum(r['terminal']=='timeout' for r in arm),
                             min_gap_mm=min(gaps,default=None),
                             mean_time_s=float(np.mean([r['elapsed_s'] for r in passed])) if passed else None)
    paired_ok = [r for r in rows if r['learned']['passed'] and r['manual']['passed']]
    shared = {'trials':len(paired_ok)}
    for name in ('learned','manual'):
        times = [r[name]['elapsed_s'] for r in paired_ok]
        shared[name+'_mean_s'] = float(np.mean(times)) if times else None
    report = dict(shared_success=shared,policy_sha256=checkpoint,goal_m=6.2,timeout_s=30,request_mps=.6,
                  summary=summary,demo=demo,holdout=rows)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return summary


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=3)
    a = p.parse_args()
    print(evaluate(a.path,a.jobs))
