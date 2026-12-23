"""Independent irregular profiles, elevation changes and camera dropouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .continuous_terrain import (BASELINE, BANDS, MODES, RouteFinish, StairFinish, score, summarize)
from .d435_run import digest
from .mixed import START, DT, course, episode
from .mixed_eval import write_csv
from .robust_env import Perturb
from .timing import TimingDriver
from .timing_eval import Recorder

SEED = 262501
ROUTES = ('rollers','dip','speed_bumps','rough_grade','stairs_60','stairs_70','stairs_80',
          'mixed_60','irregular')


def panels(name,seed):
    rng = np.random.default_rng(seed)
    if name=='rollers':
        # A trough and a crest every 0.9 m, 4–7 cm peak to trough.
        amp = rng.uniform(.02,.035)
        return [(1.+i*.075, float(amp*np.sin(i*np.pi/6)) if i%6 else 0.) for i in range(49)]
    if name=='dip':
        h = rng.uniform(.055,.095)
        return [(1.,0.),(1.7,0.),(2.05,-h),(2.40,-h),(2.75,0.),(3.55,0.),
                (3.83,-h*.7),(4.08,-h*.7),(4.36,0.)]
    if name=='speed_bumps':
        points = [(.9,0.)]
        for x in (1.35,2.62,3.6):
            h = float(rng.uniform(.04,.065))
            points.extend([(x,0.),(x+.19,h),(x+.29,h),(x+.48,0.)])
        return points
    return None


def cases():
    rng = np.random.default_rng(SEED)
    for j,(band,lo,hi) in enumerate(BANDS):
        for k in range(4):
            i = 4*j+k
            v = float(lo+(hi-lo)*(k+rng.random())/4.)
            start = float(rng.uniform(-.30,.30))
            seed = SEED*1000+i
            for rid,route in enumerate(ROUTES):
                heights,gaps = (),()
                mixed = route in ('mixed_60','irregular')
                if route=='irregular':
                    heights = tuple(map(float,rng.uniform(.048,.071,4)))
                    gaps = tuple(map(float,rng.uniform(.27,.34,3)))
                elif mixed or route.startswith('stairs'):
                    heights = (int(route[-2:])*.001,)*4
                    gaps = (.30,)*3
                kind = 'mixed' if mixed else 'stairs' if heights else 'plain'
                grade = float((-1)**k*rng.uniform(4.,8.)) if mixed or route=='rough_grade' else 0.
                first = 6.30 if mixed else 2.
                drive = 9.4 if mixed else 5. if heights else 6.6
                yield dict(case=12*rid+i+1,route=route,kind=kind,seed=41+i%3,split=band,
                           speed=v,start=start,layout=seed,sensor_seed=seed+500,grade_deg=grade,
                           drive_m=drive,brake_tick=START+round(drive/v/DT),risers=len(heights),
                           heights_m=heights,gaps_m=gaps,window_start_m=first-.25 if heights else .7,
                           window_end_m=first+sum(gaps)+.25 if heights else 5.)


def pair(task):
    path,m = task
    geometry = (m['heights_m'],m['gaps_m']) if m['risers'] else None
    world = course(m['kind'],seed=m['layout'],grade=m['grade_deg'],d435=True,
                   stair_geometry=geometry,approach=panels(m['route'],m['layout']))
    if geometry:
        first = 6.30 if m['kind']=='mixed' else 2.
        expected = [(first+sum(geometry[1][:i]),sum(geometry[0][:i+1])) for i in range(4)]
        np.testing.assert_allclose(world.edges,expected,atol=1.e-10,rtol=0.)
    audit = StairFinish if geometry else partial(RouteFinish,window=(.7,5.))
    rows = []
    for mode,w in zip(MODES,(BASELINE,path)):
        driver = Recorder(TimingDriver(m['seed'],w,d435=True),mode)
        link = Perturb('sensor',m['sensor_seed'])
        row,steps,_ = episode(world,driver,m['speed'],m['brake_tick'],m['start'],
                              audit_type=audit,perturb=link)
        driver.annotate(row,steps)
        item = score(m,row,steps)
        item.update(camera_frames=link.frames,dropped=link.dropped)
        rows.append(item)
    return rows


def evaluate(out,weights,jobs=8):
    start = perf_counter()
    hashes = [digest(w) for w in (BASELINE,weights)]
    specs = sorted(cases(),key=lambda m:-m['brake_tick'])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = list(pool.map(pair,[(weights,m) for m in specs]))
    rows = sorted((r for rs in batches for r in rs),key=lambda r:r['case'])
    if hashes!=[digest(w) for w in (BASELINE,weights)]:
        raise ValueError('Policy changed during stress test')
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'episodes.csv',rows)
    scores = {}
    for route in ROUTES:
        g = scores[route] = {}
        for mode in MODES:
            group = [r for r in rows if r['route']==route and r['mode']==mode]
            if len(group)!=12:
                raise ValueError('Expected twelve approaches')
            g[mode] = summarize(group)
        print(route,*(g[k]['hit'] for k in MODES),flush=True)
    report = dict(seed=SEED,before_sha256=hashes[0],after_sha256=hashes[1],
                  trials=len(specs),elapsed_s=perf_counter()-start,routes=scores)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    evaluate(args.out,args.weights,args.jobs)
