"""Paired manual vs learned D1 commands; positions used only by the observer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .drive_server import Session,WEIGHTS
from .step_env import DT
from .vector_policy import FILE,read

SEED = 276892


def cases():
    rng = np.random.default_rng(SEED)
    for i in range(16):
        n = int(rng.integers(94,172))
        idle = int(rng.integers(2,32))
        v = float(rng.uniform(.38,.78))
        u = float(rng.uniform(.105,.228))
        r = float(rng.uniform(.20,.58))
        for sign in (-1,1):
            yield 'side',idle,[(0.,sign*u,0.,n)]
            yield 'diagonal',idle,[(v,sign*u,0.,n)]
            yield 'return',idle,[(0.,sign*u,0.,n),(0.,0.,0.,50),(0.,-sign*u,0.,n)]
            yield 'curve',idle,[(v,sign*u*(1 if i%2 else -1),sign*r,95)]
    for sign in (-1,1):
        yield 'key_side',0,[(0.,sign*.18,0.,150)]
        yield 'key_diagonal',0,[(.6,sign*.18,0.,150)]
        yield 'key_return',0,[(0.,sign*.18,0.,125),(0.,0.,0.,60),(0.,-sign*.18,0.,125)]
    for v in (.8,1.,1.25,1.5,1.8,2.,2.1,2.2):
        yield 'straight',0,[(v,0.,0.,250)]


def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


def run(case,old=False,weights=None):
    group,idle,commands=case
    s=Session('flat',legacy=old,policy=weights)
    p=s.p
    for _ in range(idle):
        s.step(0.)
    start=p.d.qpos[:2].copy()
    yaw0=math.atan2(p.d.xmat[p.b,3],p.d.xmat[p.b,0])
    dx=dy=heading=0.
    trace=[]
    ticks=sum(cmd[-1] for cmd in commands)
    for vx,vy,r,n in commands+[(0.,0.,0.,90)]:
        for _ in range(n):
            now=len(trace)*DT
            s.command(dict(speed=vx,vy=vy,yaw_rate=r),now)
            s.step(now)
            # Integrate the requested twist in the initial body frame.
            phi=heading+.5*r*DT
            dx+=(vx*math.cos(phi)-vy*math.sin(phi))*DT
            dy+=(vy*math.cos(phi)+vx*math.sin(phi))*DT
            heading+=r*DT
            rot=p.d.xmat[p.b].reshape(3,3)
            yaw=math.atan2(rot[1,0],rot[0,0])-yaw0
            tilt=math.acos(max(-1.,min(1.,rot[2,2])))
            px,py=p.d.qpos[:2]-start
            trace.append((px,py,math.degrees(wrap(yaw-heading)),math.degrees(tilt),
                          p.d.qvel[0],p.d.qvel[1],px-dx,py-dy))
            if s.terminal:
                break
        if s.terminal:
            break
    a=np.array(trace)
    stop=float(np.hypot(a[-25:,4],a[-25:,5]).max())
    complete=len(a)==ticks+90
    x,y,h,_,_,_,ex,ey=a[-1]
    vmax=int(min(len(a),ticks))
    summary=dict(mode='manual' if old else 'learned',group=group,idle=idle,
        commands=json.dumps(commands,separators=(',',':')),ticks=ticks,terminal=s.terminal,
        completed=bool(complete),stopped=bool(complete and stop<=.05),stop_peak=stop,
        x_m=x,y_m=y,error_x_m=abs(ex),error_y_m=abs(ey),error_xy_m=math.hypot(ex,ey),
        yaw_error_deg=abs(h),peak_yaw_error_deg=float(max(abs(a[:,2]))),
        max_tilt_deg=float(a[:,3].max()),
        cruise_mps=float(np.mean(a[max(0,vmax-75):vmax,4])),
        max_mps=float(a[:vmax,4].max()),brake_m=float(max(a[vmax-1:,0])-a[vmax-1,0]))
    if group=='straight':
        summary['requested_mps']=commands[0][0]
        summary['applied_mps']=min(.8,commands[0][0]) if old else commands[0][0]
    return summary


def pair(case):
    return [run(case,True),run(case)]


def terrain(task):
    name,v=task
    goal=7.8 if name=='mixed_60' else 7.5 if name.startswith('slope') else 3.55
    result={}
    for old in (True,False):
        s=Session(name,legacy=old)
        h=sha256()
        for i in range(round((goal/v+3)*50)):
            s.command(dict(speed=v),i*DT)
            s.step(i*DT)
            h.update(s.p.d.qpos.tobytes())
            if s.p.d.qpos[0]>=goal or s.terminal:
                break
        result['manual' if old else 'learned']=dict(
            passed=bool(not s.terminal and s.p.d.qpos[0]>=goal),
            terminal=s.terminal,ticks=i+1,trajectory_sha256=h.hexdigest())
    return dict(name=name,v=v,identical=result['manual']==result['learned'],**result)


def evaluate(out,jobs):
    start=perf_counter()
    out.mkdir(exist_ok=True,parents=True)
    fingerprint=sha256(FILE.read_bytes()).hexdigest()
    specs=list(cases())
    controls=[('stairs_'+str(h),v/100) for h in (50,60,70,80) for v in range(45,81)]
    controls.extend((c,.60) for c in ('slope','slope_inv','mixed_60','uneven','rollers','bumps','dip'))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=[dict(case=i,**r) for i,both in enumerate(pool.map(pair,specs)) for r in both]
        with (out/'episodes.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[-1]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        stats={}
        for group in dict.fromkeys(r['group'] for r in rows):
            stats[group]={}
            for arm in ('manual','learned'):
                rs=[r for r in rows if r['group']==group and r['mode']==arm]
                stats[group][arm]=dict(n=len(rs),stopped=sum(r['stopped'] for r in rs),
                    **{k:float(np.mean([r[k] for r in rs])) for k in
                       ('error_x_m','error_y_m','error_xy_m','yaw_error_deg','peak_yaw_error_deg','max_tilt_deg')})
            print(group,[(v['stopped'],round(v['error_xy_m'],4),round(v['yaw_error_deg'],2))
                         for v in stats[group].values()],flush=True)
        check=list(pool.map(terrain,controls))
    if fingerprint!=sha256(FILE.read_bytes()).hexdigest():
        raise RuntimeError('Weights changed')
    result=dict(seed=SEED,velocity_sha256=fingerprint,terrain_sha256=sha256(WEIGHTS.read_bytes()).hexdigest(),
                trials=len(specs),stats=stats,terrain_pairs=len(check),
                identical=sum(r['identical'] for r in check),elapsed_s=perf_counter()-start,
                straight=[r for r in rows if r['group']=='straight' and r['mode']=='learned'],
                regression=check)
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('terrain',result['identical'],len(check),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    evaluate(args.out,args.jobs)
