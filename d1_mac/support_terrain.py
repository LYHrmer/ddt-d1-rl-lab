"""Single fixed-layout regression of every non-quad, non-sprint forward course.

Run from the repository root with the previous and current Pages builds.
Default compares Tempo with Support. --range compares Support with Range.
--flow compares Range and Flow Pages, plus fresh native Range against the
previously measured native Range records (no new native motion policy).
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .nav_world import COURSES as NAVIGATION
from .drive_server import COURSES, DT, FUSED, OFFROAD, Session, world_for

HERE = Path(__file__).parent


def scenarios():
    for name in COURSES:
        if name in OFFROAD or name in NAVIGATION or name=='flat':
            continue
        world = world_for(name)
        goal = getattr(world, 'goal', None)
        if goal is None:
            goal = 16.35 if name in FUSED else 6.2 if name == 'slalom' else world.profile[-2][0]+.70
        speed = 2.2 if name in FUSED else .60
        # Same 45 s / 90 s windows as web_balance. The driver slows for terrain.
        yield dict(name=name, speed=speed, goal=float(goal), ticks=round((90. if goal>20. else 45.)/DT))


def native(spec, support, *, use_range=False, session=Session):
    s = session(spec['name'], support=support, use_range=use_range)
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


def evaluate(old, new, out, *, use_range=False, flow=False):
    specs = list(scenarios())
    expected = {k for k in COURSES if k not in NAVIGATION and k!='flat' and not k.startswith('quad_')}
    if len(expected)!=17 or expected!={r['name'] for r in specs}:
        raise ValueError('Check the non-quad course list')
    native_rows = {}
    # One native rollout and one WASM rollout at a time.
    cmd = ['node',str(HERE/'test_support_terrain.mjs'),str(old),str(new)]
    if flow:
        cmd.append('--flow')
        prior = json.loads((HERE/'results/range/terrain.json').read_bytes())
        if specs != prior['specs']:
            raise ValueError('Range scenarios changed')
    elif use_range:
        cmd.append('--range')
    with subprocess.Popen(cmd,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as wasm:
        wasm.stdin.write(json.dumps(specs))
        wasm.stdin.close()
        for spec in specs:
            a = prior['mac'][spec['name']]['new'] if flow else native(spec,use_range)
            b = native(spec,True,use_range=use_range or flow)
            native_rows[spec['name']] = dict(old=a,new=b)
            print('mac',spec['name'],a['terminal'],b['terminal'],a==b,flush=True)
        records = wasm.stdout.read()
        if wasm.wait():
            raise RuntimeError('WASM rollout failed')
    web_rows = json.loads(records)
    if flow and any(pair['old']!=prior['web'][name]['new'] for name,pair in web_rows.items()):
        raise ValueError('Range Pages baseline changed')
    save_report(specs,native_rows,web_rows,out,use_range=use_range,flow=flow)


def save_report(specs,native_rows,web_rows,out, *, use_range=False, flow=False):
    if set(native_rows)!={s['name'] for s in specs} or set(native_rows)!=set(web_rows):
        raise ValueError('Unexpected courses')
    report = dict(command='constant forward speed from rest',physics_hz=500,control_hz=50,
                  stall='less than 0.04 m in 2.5 s',
                  trajectory='SHA-256 of little-endian float64 qpos, qvel and ctrl at t=0 and every control tick',
                  mac_pair='Session use_range=False then True' if use_range else 'Session support=False then True',
                  web_pair='Support then Range Pages builds' if use_range else 'Tempo then Support Pages builds',
                  specs=specs,mac=native_rows,web=web_rows)
    if flow:
        report.update(mac_pair='Archived Range then current Range',
                      web_pair='Range then Flow Pages builds')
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--range',dest='use_range',action='store_true',help='compare Support and Range')
    group.add_argument('--flow',action='store_true',help='compare Range and Flow')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    name='flow' if args.flow else 'range' if args.use_range else 'support'
    evaluate(args.old,args.new,args.out or HERE/'results'/name/'terrain.json',use_range=args.use_range,flow=args.flow)
