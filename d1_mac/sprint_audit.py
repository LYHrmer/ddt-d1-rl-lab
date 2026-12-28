"""Measure D1 straight-line world velocity and braking on the extended flat track."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .drive_server import Session
from .step_env import DT, SPRINT_RATE, SPRINT_TORQUE
from .vector_policy import FILE


OUTPUT = Path(__file__).parent/'results/traction/sprint.json'
SPEEDS = (2.2, 2.3, 3., 4., 5.)
TRANSITIONS = ((2.2,4), (5.,4), (3.,3), (5.,3), (2.2,3))
DIRECTIONS = [(v,r) for v in (0.,-.25,.25) for r in (0.,-.70,.70) if v or r]


def measure(sequence, *, session=Session):
    """Drive then hold a zero command for 3 s. Use 50 Hz observer samples only."""
    s = session('flat')
    p = s.p
    samples, stages = [], []
    for target, seconds in (*sequence, (0.,3)):
        start = len(samples)
        for _ in range(round(seconds/DT)):
            now = len(samples)*DT
            s.command(dict(speed=target), now)
            s.step(now)
            if s.terminal:
                raise RuntimeError(f'Unexpected termination at {now:.2f} s: {s.terminal}')
            samples.append((*p.d.qpos[:2], *p.d.qvel[:2], math.degrees(p.pitch())))
        if target:
            stages.append(dict(target_mps=target, start_s=start*DT, duration_s=seconds,
                               wheel_scale_rad_s=float(p.scale[3]), wheel_limit_nm=float(p.limits[3]),
                               final_1s_mps=float(np.mean([r[2] for r in samples[-50:]]))))
    x,y,vx,vy,pitch = np.asarray(samples).T
    release = len(samples)-round(3/DT)-1
    stop = np.hypot(vx[release+1:], vy[release+1:])
    moving = np.flatnonzero(stop>.05)
    stopped = bool(max(stop[-25:])<=.05)
    result = dict(peak_mps=float(vx.max()), release_x_m=float(x[release]),
                  brake_m=float(x[release:].max()-x[release]), final_mps=float(vx[-1]),
                  settled_s=((int(moving[-1])+2)*DT if len(moving) else 0.) if stopped else None,
                  stopped=stopped, max_y_m=float(np.abs(y).max()),
                  peak_pitch_deg=float(np.abs(pitch).max()))
    if len(sequence)==1:
        target = sequence[0][0]
        cruise = vx[250:500]
        reached = np.flatnonzero(vx[:500]>=.95*target)
        result.update(target_mps=target, cruise_mps=float(cruise.mean()),
                      rmse_mps=float(np.sqrt(np.mean((cruise-target)**2))),
                      t95_s=(int(reached[0])+1)*DT if len(reached) else None)
    else:
        result['segments'] = stages
    return result


def change_direction(vy, yaw_rate, *, session=Session):
    """Start a 3 s turn or lateral command at speed, then brake for 3 s."""
    s = session('flat')
    p = s.p
    handoff = entry = None
    samples = []
    for i in range(450):
        cmd = dict(speed=5. if i<300 else 0.)
        if 150<=i<300:
            cmd.update(vy=vy, yaw_rate=yaw_rate)
        before = float(np.linalg.norm(p.d.qvel[:2]))
        s.command(cmd, i*DT)
        s.step(i*DT)
        if handoff is None and (s.vy or s.yaw_rate):
            handoff = (i-150)*DT
            entry = before
        r = p.d.xmat[p.b]
        roll = math.degrees(math.atan2(r[7],r[8]))
        pitch = math.degrees(math.atan2(-r[6],math.hypot(r[0],r[3])))
        samples.append((float(np.linalg.norm(p.d.qvel[:2])), roll, pitch, p.d.qpos[1]))
        if s.terminal:
            break
    speed, roll, pitch, y = np.abs(samples).T
    return dict(vy=vy, yaw_rate=yaw_rate, terminal=s.terminal,
                speed_before_mps=float(speed[149]) if len(speed)>149 else None,
                brake_before_turn_s=handoff, turn_entry_mps=entry,
                peak_roll_deg=float(roll.max()), peak_pitch_deg=float(pitch.max()),
                max_y_m=float(y.max()), stopped=bool(len(speed)==450 and speed[-25:].max()<=.05))


def evaluate(*, session=Session):
    fingerprint = sha256(FILE.read_bytes()).hexdigest()
    records = [measure(((v,10),), session=session) for v in SPEEDS]
    transitions = measure(TRANSITIONS, session=session)
    direction = [change_direction(v, r, session=session) for v, r in DIRECTIONS]
    if sha256(FILE.read_bytes()).hexdigest()!=fingerprint:
        raise ValueError('Vector checkpoint changed during evaluation')
    return dict(vector_sha256=fingerprint, sample_hz=round(1/DT), drive_s=10,
                cruise_s=[5,10], brake_s=3, wheel_scale_rad_s=SPRINT_RATE,
                wheel_limit_nm=SPRINT_TORQUE, records=records, transitions=transitions,
                direction_changes=direction)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?', default=OUTPUT)
    dest = parser.parse_args().path
    report = evaluate()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for row in report['records']:
        print(row['target_mps'], 'cruise', round(row['cruise_mps'],4),
              'braking', round(row['brake_m'],3), 'stopped', row['stopped'])
