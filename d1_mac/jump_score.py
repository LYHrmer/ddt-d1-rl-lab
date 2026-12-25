"""Replay test_nav_cross --native --trace; audit full-body separation at 500 Hz."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import math

import mujoco as mj
import numpy as np

from .drive_server import Session, DT


def audit(row,frames=None):
    s = Session('nav_hub',challenge=row['challenge'])
    if row.get('recoveryBaseline'):
        from .jump_recovery import recovery_weights
        from .grip_online import Online
        s.crossing.weights = recovery_weights()
        s.grip = Online()
    if row.get('previous'):
        from .jump_motor import motor_weights
        s.crossing.weights = motor_weights()
        s.grip = None
    if row.get('powerBaseline'):
        from .jump_motor import power_weights
        from .grip_policy import Grip
        s.crossing.weights = power_weights()
        s.grip = Grip()
    domain = row.get('domain') or {}
    if domain:
        from .p0_meter import apply_domain
        apply_domain(s.p,domain)
    delay = int(domain.get('delay',0))
    pending = []
    p,rail = s.p,s.rail_geom
    m,d = p.m,p.d
    radius,half = m.geom_size[p.w[0],:2]
    parts = [i for i in range(m.ngeom) if m.geom_bodyid[i] and (
        m.geom_contype[i]&m.geom_conaffinity[rail] or m.geom_conaffinity[i]&m.geom_contype[rail])]
    record = s.sensors.record
    nearest = wheel = 1.
    streak = longest = 0
    flight = pitch = peak = 0.
    part = None
    start = 0.

    def measure(plant,action):
        nonlocal nearest,wheel,streak,longest,flight,pitch,peak,part,start
        record(plant,action)
        if not d.ncon:
            if not streak:
                start = d.qpos[0]
            streak += 1
            if streak>longest:
                longest,flight = streak,d.qpos[0]-start
        else:
            streak = 0
        pitch = max(pitch,abs(math.degrees(p.pitch())))
        if not 1.<d.qpos[0]<4.:
            return
        axis = np.abs(d.geom_xmat[p.w,8])
        bottom = d.geom_xpos[p.w,2]-radius*np.sqrt(np.maximum(0.,1.-axis*axis))-half*axis
        peak = max(peak,float(min(bottom)))
        for k in parts:
            gap = mj.mj_geomDistance(m,d,k,rail,.6,None)
            if gap<nearest:
                nearest,part = gap,m.body(m.geom_bodyid[k]).name
            if k in p.w:
                wheel = min(wheel,gap)

    s.sensors.record = measure

    def capture():
        from .traction_policy import observe
        f = s.snapshot()
        f['force'] = observe(p)[0]
        axis = np.abs(d.geom_xmat[p.w,8])
        f['bottom'] = float(min(d.geom_xpos[p.w,2]-radius*np.sqrt(np.maximum(0.,1.-axis*axis))-half*axis))
        f['gap'] = min(mj.mj_geomDistance(m,d,k,rail,.6,None) for k in parts)
        frames.append(f)

    if frames is not None:
        capture()
    for i,f in enumerate(row['trace']):
        if abs(f['x']-d.qpos[0])>1.e-7 or abs(f['y']-d.qpos[1])>1.e-7:
            raise ValueError('Replay diverged')
        if i+1<len(row['trace']):
            for j in range(row['dt']//20):
                pending.append(f['cmd'] if not j else None)
                cmd = pending.pop(0) if len(pending)>delay else None
                if cmd is not None:
                    s.command(cmd,p.tick*DT)
                s.step(p.tick*DT)
                if frames is not None:
                    capture()
    if frames is not None:
        assert math.isclose(frames[-1]['energy']['batteryJ'],row['energy']['batteryJ'])
    if row['success']:
        assert not s.terminal and longest*m.opt.timestep>.2 and nearest>0.
    else:
        assert s.terminal==row['state']
        # A final mj_forward can first report contact after the last
        # substep callback. Include its signed separation, not extra airtime.
        for c in d.contact:
            if rail in c.geom:
                k = c.geom[0] if c.geom[1]==rail else c.geom[1]
                if c.dist<nearest:
                    nearest,part = float(c.dist),m.body(m.geom_bodyid[k]).name
                if k in p.w:
                    wheel = min(wheel,float(c.dist))
    return dict(challenge=row['challenge'],action=row['action'],periodMs=row['dt'],
                approachCommand=row['pace'],decisionMps=round(row['obs'][4],5),result=row['state'],
                seconds=row['seconds'],errorM=row['error'],flightS=round(longest*m.opt.timestep,4),
                flightM=round(flight,5),wheelPeakM=round(peak,5),peakPitchDeg=round(pitch,4),
                bodyGapM=round(nearest,6),wheelGapM=round(wheel,6),closestPart=part)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('files',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    runs = [json.loads(l) for p in args.files for l in p.read_text().splitlines()]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(audit,[r for r in runs if r['action'] in ('manual','jump')]))
    with args.out.open('w') as stream:
        w = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
