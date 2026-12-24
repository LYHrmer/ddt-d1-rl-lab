"""Paired independent-leg driving evaluation. Geometry is available only to the scorer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from .drive_server import Session,world_for
from .quad_world import COURSES
from .quad_policy import FILE,INIT
from .step_env import R

FRESH=tuple(range(43101,43113))
FINAL=tuple(range(44101,44113))


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def run(name,seed=0,speed=.6,*,quad=True,weights=None,callback=None,blind=False,traction=False,traction_weights=None,feedback=True,
        relay=False,relay_weights=None,switches=(),stride=False,stride_weights=None,
        tempo=False,tempo_weights=None,support=False,support_weights=None,
        use_range=False,range_weights=None):
    """Record commanded and physical motion separately at 50 Hz, incl. the startup stance."""
    if name not in COURSES or not .3<=speed<=.8:
        raise ValueError('Expected an off-road track and a forward command')
    if quad:
        s=Session(name,layout=seed,quad=True,quad_weights=weights,blind=blind,
                  traction=traction,traction_weights=traction_weights,feedback=feedback,
                  tempo=tempo,tempo_weights=tempo_weights,
                  support=support,support_weights=support_weights,
                  use_range=use_range,range_weights=range_weights,
                  stride=stride,stride_weights=stride_weights,relay=relay,relay_weights=relay_weights)
    else:
        # Allow the complete earlier fused Summit stack to see these same pieces.
        s=Session('fusion',world=world_for(name,seed),balance=True,quad=False,blind=blind)
    p=s.p
    # Optional speed setpoints take effect at the next control tick in
    # the controller. Neither distance nor scene identity drives a change.
    last=0.
    for when,v in switches:
        if not (last<when and math.isfinite(when) and .3<=v<=.8):
            raise ValueError('Expected increasing times and valid forward speeds')
        last=when
    limit=math.ceil((s.goal/min([speed]+[v for _,v in switches])*1.6+3.)/.02)
    commands=np.full(limit+1,float(speed))
    for when,v in switches:
        commands[1+math.ceil(when/.02):]=v
    q=np.zeros((limit+1,10))
    wh=np.zeros((limit+1,4,3))
    rock0=p.d.qpos[23:].reshape(-1,7)[:,:2].copy()
    slide=np.zeros(len(rock0))
    reason='timeout'
    for i in range(limit+1):
        if i:
            t=(i-1)*.02
            s.command(dict(speed=float(commands[i])),t)
            s.step(t)
        if callback:
            callback(s)
        r=p.d.xmat[p.b]
        x,y=p.d.qpos[:2]
        q[i]=[x,y,p.d.qvel[0],math.degrees(math.atan2(r[7],r[8])),
              math.degrees(math.atan2(-r[6],math.hypot(r[0],r[3]))),
              math.degrees(math.atan2(r[3],r[0])),*-p.last_legs[:,2]]
        wh[i]=p.d.geom_xpos[p.w]
        if len(rock0):
            change=p.d.qpos[23:].reshape(-1,7)[:,:2]-rock0
            slide=np.maximum(slide,np.sqrt((change**2).sum(axis=1)))
        if s.terminal:
            reason=s.terminal if s.terminal!='finish' or x>=s.goal else 'outside'
            break
        if i>=125 and x-q[i-125,0]<.04:
            reason='stall'
            break
    q=q[:i+1]
    wh=wh[:i+1]
    legs=q[:,6:]
    v=q[min(50,i):,2]
    reference=commands[min(50,i):i+1] if switches else speed
    maxima=np.abs(q).max(axis=0)
    peak_roll,peak_pitch,peak_yaw=maxima[3:6]
    passed=reason=='finish'
    stable=passed and peak_roll<12. and peak_pitch<12. and peak_yaw<15. and maxima[1]<.20
    # Approach windows are anchored to the original footprint, including any
    # stones that have subsequently slid away. No contact state enters Quad.
    events=[]
    for g in s.world.pieces:
        if not g['name'].startswith(('rock_', 'split_', 'low_')):
            continue
        a,b,_=g['size']
        w,_,_,z=g['quat']
        c,sn=1-2*z*z,2*z*w
        cx,cy,_=g['pos']
        entry=cx-a*abs(c)-b*abs(sn)
        for leg in (0,2) if cy>0 else (1,3):
            d=entry-wh[:,leg,0]
            window=(d>0)&(d<.24)
            # Sample at the leading edge, never count a wheel that missed
            # the stone laterally as a successful pre-lift.
            hit=bool((d<=0).any())
            at=int(np.argmin(abs(d)))
            aligned=abs(wh[at,leg,1]-cy)<=a*abs(sn)+b*abs(c)+.025
            rise=wh[:,leg,2]-R
            lifted=window&(legs[:,leg]>.05)&(rise>.010)
            good=hit and aligned and bool(lifted.any())
            # A stricter, conservative measure: wheel centre is still more
            # than one radius ahead of the original obstacle footprint.
            early=bool(good and (lifted & (d>R)).any())
            events.append(dict(piece=g['name'],leg=leg,crossed=hit,aligned=bool(hit and aligned),
                               lifted=bool(good),early=early,peak_mm=round(float(rise[window].max(initial=0))*1e3,3)))
    diff=np.abs(legs[:,::2]-legs[:,1::2])
    return dict(name=name,seed=seed,speed=speed,layout=digest(s.world.pieces),terminal=reason,
                passed=bool(passed),stable=bool(stable),goal=s.goal,time_s=i*.02,x=float(x),
                max_y_m=float(maxima[1]),roll_deg=float(peak_roll),pitch_deg=float(peak_pitch),
                yaw_deg=float(peak_yaw),roll_rms_deg=float(np.mean(q[:,3]**2)**.5),
                mean_mps=float(v.mean()),speed_rmse=float(np.mean((v-reference)**2)**.5),
                min_mps=float(v.min()),slide_mm=(1000*slide).tolist(),
                peak_flex=legs.max(axis=0).tolist(),max_split_rad=float(diff.max()),
                smooth=float(np.mean(np.abs(np.diff(legs,axis=0)))),
                targets=len(events),lifted=sum(e['lifted'] for e in events),
                aligned=sum(e['aligned'] for e in events),events=events)


def test_case(args):
    name,seed,speed,arm=args
    return run(name,seed,speed,quad=arm!='summit',blind=arm=='no_depth',
               weights=INIT if arm=='initial' else None)


def summary(rows):
    completed=[r for r in rows if r['passed']]
    metrics=dict(n=len(rows),passed=len(completed),stable=sum(r['stable'] for r in rows),
                 failed=[r['seed'] for r in rows if not r['passed']],
                 unstable=[r['seed'] for r in completed if not r['stable']])
    for key in ('roll_deg','roll_rms_deg','pitch_deg','yaw_deg','mean_mps','speed_rmse','max_y_m','time_s'):
        metrics['mean_'+key]=float(np.mean([r[key] for r in completed])) if completed else None
    for key in ('targets','lifted','aligned'):
        metrics[key]=sum(r[key] for r in rows)
    metrics['early']=sum(e['early'] for r in rows for e in r['events'])
    return metrics


def evaluate(path,jobs,*,first=False):
    from .summit_audit import policy
    start=perf_counter()
    checks=dict(**policy(True),quad_sha256=hashlib.sha256(FILE.read_bytes()).hexdigest())
    groups={'default':[(k,0,.60) for k in COURSES],
            'independent':[(k,seed,.60) for seed in FRESH for k in COURSES],
            'speed':[(k,seed,speed) for seed in range(43201,43205)
                     for speed in (.52,.68) for k in COURSES]}
    if not first:
        # Stage two mines only the failures from the first audit. Preserve
        # every earlier outcome in the report and keep a new test partition.
        groups['repeat']=groups['independent']
        groups['independent']=[(k,seed,.60) for seed in FINAL for k in COURSES]
    result={}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label,schedule in groups.items():
            arms=('summit','initial','no_depth','quad') if label not in ('speed','repeat') else ('quad',)
            tasks=[(*case,arm) for case in schedule for arm in arms]
            rows=list(pool.map(test_case,tasks))
            cases=[dict(zip(arms,rows[i:i+len(arms)],strict=True)) for i in range(0,len(rows),len(arms))]
            for case in cases:
                if len({r['layout'] for r in case.values()})!=1:
                    raise ValueError('Unpaired geometry')
            stats={}
            for name in COURSES:
                stats[name]={}
                for arm in arms:
                    selected=[r[arm] for r in cases if r[arm]['name']==name]
                    stats[name][arm]=summary(selected)
                print(label,name,[(k,v['passed'],v['stable']) for k,v in stats[name].items()],flush=True)
            result[label]=dict(stats=stats,cases=cases)
    if checks!=dict(**policy(True),quad_sha256=hashlib.sha256(FILE.read_bytes()).hexdigest()):
        raise ValueError('Weights changed during evaluation')
    report=dict(**checks,elapsed_s=perf_counter()-start,jobs=jobs,physics_hz=500,sample_hz=50,
                stalled='Less than 4 cm progress in 2.5 s',
                stable='Finish, peak |pitch| and |roll| < 12 deg, |yaw| < 15 deg and |y| < 0.20 m',
                groups=result)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    p.add_argument('--first',action='store_true',help='Use the initial audit split before hard-case training')
    args=p.parse_args()
    evaluate(args.out,args.jobs,first=args.first)
