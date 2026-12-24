"""Single fixed-layout regression of every non-quad, non-sprint driving route.

Run from the repository root with the previous and current Pages builds.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .drive_server import COURSES, DT, FUSED, OFFROAD, Session, world_for

HERE = Path(__file__).parent


def scenarios():
    for name in COURSES:
        if name in OFFROAD or name == 'flat':
            continue
        world = world_for(name)
        goal = getattr(world, 'goal', None)
        if goal is None:
            goal = 16.35 if name in FUSED else 6.2 if name == 'slalom' else world.profile[-2][0]+.70
        speed = 2.2 if name in FUSED else .60
        # Same 45 s / 90 s windows as web_balance. The driver slows for terrain.
        yield dict(name=name, speed=speed, goal=float(goal), ticks=round((90. if goal>20. else 45.)/DT))


def native(spec, support):
    s = Session(spec['name'], support=support)
    if s.quad is not None:
        raise ValueError('Unexpected off-road controller')
    digest = sha256()
    xs = []
    roll = pitch = lateral = 0.
    terminal = 'timeout'
    for tick in range(spec['ticks']+1):
        if tick:
            now = (tick-1)*DT
            s.command(dict(speed=spec['speed']),now)
            s.step(now)
        d = s.p.d
        for arr in (d.qpos,d.qvel,d.ctrl):
            digest.update(np.asarray(arr,dtype='<f8').tobytes())
        x,y = map(float,d.qpos[:2])
        r = d.xmat[s.p.b]
        xs.append(x)
        pitch = max(pitch,abs(math.degrees(math.atan2(-r[6],math.hypot(r[0],r[3])))))
        roll = max(roll,abs(math.degrees(math.atan2(r[7],r[8]))))
        lateral = max(lateral,abs(y))
        if s.terminal and s.terminal!='finish':
            terminal = s.terminal
        elif x < -2.4 or abs(y)>s.width/2-.32:
            terminal = 'boundary'
        elif x>=spec['goal']:
            terminal = 'finish'
        elif s.terminal:
            terminal = 'early_finish'
        elif tick>=125 and x-xs[tick-125]<.04:
            terminal = 'stall'
        else:
            continue
        break
    return dict(terminal=terminal,time_s=tick*DT,x=x,max_y_m=lateral,roll_deg=roll,pitch_deg=pitch,
                trajectory_sha256=digest.hexdigest())


def summarize(pairs):
    rows = list(pairs.values())
    return dict(n=len(rows),identical=sum(row['old']==row['new'] for row in rows),
                **{arm:sum(row[arm]['terminal']=='finish' for row in rows) for arm in ('old','new')})


def evaluate(old, new, out):
    specs = list(scenarios())
    expected = {k for k in COURSES if k!='flat' and not k.startswith('quad_')}
    if len(expected)!=17 or expected!={r['name'] for r in specs}:
        raise ValueError('Check the non-quad course list')
    native_rows = {}
    # One native rollout and one WASM rollout at a time.
    with subprocess.Popen(['node',str(HERE/'test_support_terrain.mjs'),str(old),str(new)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as wasm:
        wasm.stdin.write(json.dumps(specs))
        wasm.stdin.close()
        for spec in specs:
            a,b = native(spec,False),native(spec,True)
            native_rows[spec['name']] = dict(old=a,new=b)
            print('mac',spec['name'],a['terminal'],b['terminal'],a==b,flush=True)
        records = wasm.stdout.read()
        if wasm.wait():
            raise RuntimeError('WASM rollout failed')
    save_report(specs,native_rows,json.loads(records),out)


def save_report(specs,native_rows,web_rows,out):
    if set(native_rows)!={s['name'] for s in specs} or set(native_rows)!=set(web_rows):
        raise ValueError('Unexpected courses')
    report = dict(command='constant forward speed from rest',physics_hz=500,control_hz=50,
                  stall='less than 0.04 m in 2.5 s',
                  trajectory='SHA-256 of little-endian float64 qpos, qvel and ctrl at t=0 and every control tick',
                  mac_pair='Session support=False then True',web_pair='Tempo then Support Pages builds',
                  specs=specs,mac=native_rows,web=web_rows)
    report['summary'] = {key:summarize(report[key]) for key in ('mac','web')}
    print(report['summary'])
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    if any(r['identical']!=r['n'] for r in report['summary'].values()):
        raise ValueError('One or more non-quad trajectories changed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'results/support/terrain.json')
    args=parser.parse_args()
    evaluate(args.old,args.new,args.out)
