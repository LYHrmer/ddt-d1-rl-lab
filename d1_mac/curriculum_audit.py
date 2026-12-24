"""Paired Mac simulation, D1-Continuous versus a curriculum checkpoint.

    python -m d1_mac.curriculum_audit OUT --weights PATH --jobs 8

Re-run both arms from rest. Keep the published trajectory and score schemas
for the fixed terrain set so its comparison viewer can verify exact rollouts.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache, partial
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from . import continuous_audit as previous, continuous_stress as stress, continuous_terrain as terrain
from .d435_run import digest
from .efficient_rollout import begin, finish
from .mixed import START, DT, course
from .mixed_eval import write_csv
from .robust_audit import records
from .timing import TimingDriver

ROOT = Path(__file__).parent/'results/continuous'
BASELINE = ROOT/'fit/final.npz'
REFERENCE = '63c17a737f8671c333d4508b1fde4da4368eaba4c419c0d6ba5b80f03612e0f5'
SEED = 263911
CONFIRM = 264109
MODES = terrain.MODES
ROUTES = ('stairs_60','stairs_70','stairs_80','mixed_70','irregular')
HIT = 'active_traverse_within_10pct'
STRICT = 'active_traverse_within_5pct'


def fresh(seed=SEED):
    """New starts, camera sequences and tread lengths, not for selection."""
    rng = np.random.default_rng(seed)
    for j,(band,lo,hi) in enumerate(terrain.BANDS):
        for k in range(4):
            i = 4*j+k
            v = float(lo+(hi-lo)*(k+rng.random())/4)
            start = float(rng.uniform(-.35,.35))
            layout = seed*1000+i
            gaps = tuple(map(float,rng.uniform(.265,.345,3)))
            grade = float((-1)**k*rng.uniform(5.,9.))
            for rid,route in enumerate(ROUTES):
                mixed = route in ('mixed_70','irregular')
                heights = (tuple(map(float,rng.uniform(.052,.082,4))) if route=='irregular'
                           else (int(route[-2:])*.001,)*4)
                drive,first = (9.4,6.30) if mixed else (5.,2.)
                yield dict(case=12*rid+i+1, route=route, kind='mixed' if mixed else 'stairs',
                           seed=41+i%3, split=band, speed=v, start=start, layout=layout,
                           sensor_seed=layout+500, grade_deg=grade if mixed else 0.,
                           drive_m=drive, brake_tick=START+round(drive/v/DT), risers=4,
                           heights_m=heights, gaps_m=gaps, window_start_m=first-.25,
                           window_end_m=first+sum(gaps)+.25)


def standard():
    """Same 192 clean four-step approaches, plus the two historical regressions."""
    sets = previous.groups()
    cases = [dict(m,geometry_l2=m.get('geometry_l2')) for name in (*previous.TABLE_SHA,'unseen')
             for m in sets[name] if m['suite']=='clean' or previous.key(m) in previous.ANCHORS]
    clean = [m for m in cases if m['suite']=='clean']
    if (len(clean)!=192 or sum(m['split']=='fast' for m in clean)!=48 or
            {previous.key(m) for m in cases if m['suite']!='clean'}!=set(previous.ANCHORS)):
        raise ValueError('Standard or anchor coverage changed')
    return cases


@lru_cache(maxsize=6)
def _template(path,seed):
    # begin() deep-copies these never-stepped actors, including their empty maps.
    return TimingDriver(seed,path,d435=True)


def route_world(m):
    if 'heights_m' in m:
        heights, gaps = m['heights_m'],m['gaps_m']
    else:
        _,_,h,g = terrain.ROUTES[m['route']]
        heights,gaps = tuple(v/1000. for v in h),tuple(v/1000. for v in g)
    geometry = (heights,gaps) if len(heights)==4 else None
    world = course(m['kind'], seed=m['layout'], grade=m['grade_deg'], d435=True,
                   stair_geometry=geometry, approach=stress.panels(m['route'],m['layout']))
    if heights:
        x = 6.30 if m['kind']=='mixed' else 2.
        expected = [(x+sum(gaps[:i]),sum(heights[:i+1])) for i in range(len(heights))]
        np.testing.assert_allclose(world.edges,expected,atol=1.e-10,rtol=0.)
    audit = terrain.StairFinish if geometry else partial(
        terrain.RouteFinish,window=(m['window_start_m'],m['window_end_m']))
    return world,audit


def pair(task,*,baseline=BASELINE):
    path,m = task
    history = 'suite' in m
    if history:
        world,audit,meta = None,terrain.StairAudit,m
    else:
        world,audit = route_world(m)
        meta = dict(m,scenario='sensor' if 'sensor_seed' in m else 'clean',noise_seed=m['layout'])
    episodes,risers = [],[]
    for mode,w in zip(MODES,(baseline,path),strict=True):
        run = begin(meta,audit,world=world,drive_m=m.get('drive_m',5.),template=partial(_template,w))
        if not history and run.brake!=m['brake_tick']:
            raise ValueError('Different brake schedule')
        run.driver.mode = mode
        row,steps = finish(run)
        if history:
            item,details,_ = records(mode,m,row,steps)
        else:
            item = terrain.score(m,row,steps)
            if 'sensor_seed' in m:
                item.update(camera_frames=row['camera_frames'],dropped=row['dropped_frames'])
            details = [dict(**m,mode=mode,**s) for s in steps]
        episodes.append(item)
        risers.extend(details)
    return episodes,risers


def metrics(rows):
    """No missing clearance or unfinished speed window counts as a success."""
    def stats(values):
        a = [v for v in values if v is not None]
        return dict(valid=len(a),mean=float(np.mean(a)) if a else None,minimum=min(a,default=None))
    return dict(trials=len(rows),**{k:sum(r[k] for r in rows) for k in
                ('park_pass','active_pass',HIT,STRICT,'stalled','rear23_free','rear23_positive_edge')},
                **{k:stats(r[k] for r in rows) for k in ('abs_bias_pct','rear2_edge_mm','rear3_edge_mm')},
                missed=[r['case'] for r in rows if not r[HIT]])


def summarize_routes(name,rows):
    routes = {}
    for key in dict.fromkeys(r['route'] for r in rows):
        result = routes[key] = {}
        if name=='terrain':
            kind,grade,h,g = terrain.ROUTES[key]
            result.update(kind=kind,grade_deg=grade,rises_mm=list(h),treads_mm=list(g))
        for mode in MODES:
            group = [r for r in rows if r['route']==key and r['mode']==mode]
            values = [abs(r['traverse_ratio']-1.)*100 for r in group if r['traverse_ratio'] is not None]
            result[mode] = dict(terrain.summarize(group),
                                abs_bias_pct_mean=float(np.mean(values)) if values else None)
    return routes


def save(out,name,specs,results,report):
    out.mkdir(exist_ok=True,parents=True)
    history = name=='standard'
    rows,risers,pairs = [],[],[]
    for m in specs:
        episodes,steps = results[m['case']]
        p = m.copy()
        fields = (('park_pass','active_pass',HIT,STRICT,'rear23_free','rear2_edge_mm','rear3_edge_mm',
                   'abs_bias_pct','traverse_mps','uncrossed_step') if history else
                  (*terrain.COUNTS,'traveled_m','traverse_mps','uncrossed_step','failure'))
        for mode,r in zip(MODES,episodes,strict=True):
            if r['mode']!=mode or any(r[k]!=v for k,v in m.items()):
                raise ValueError('Mismatched paired approach')
            p.update({mode+'_'+k:r[k] for k in fields})
        pairs.append(p)
        rows.extend(episodes)
        risers.extend(steps)
    if history:
        groups = {'standard':[r for r in rows if r['suite']=='clean']}
        groups['fast_standard'] = [r for r in groups['standard'] if r['split']=='fast']
        for anchor in previous.ANCHORS:
            groups['anchor_'+str(anchor[1])] = [r for r in rows if previous.key(r)==anchor]
        report['groups'] = {k:{mode:metrics([r for r in g if r['mode']==mode]) for mode in MODES}
                            for k,g in groups.items()}
    else:
        report['routes'] = summarize_routes(name,rows)
        if name=='terrain':
            report['definition'] = json.loads((ROOT/'terrain/summary.json').read_text())['definition']
    for k,v in report['groups' if history else 'routes'].items():
        print(name,k,'hits',*(v[mode][HIT if history else 'hit'] for mode in MODES),
              '/',v['after']['trials'],flush=True)
    for label,data in [('episodes',rows),('risers',risers),('pairs',pairs)]:
        write_csv(out/(label+'.csv'),data)
    with (out/'failures.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in rows if not r[HIT if history else 'hit'])
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def evaluate(out,weights,jobs=8):
    if not 1<=jobs<=8:
        raise ValueError('Use from 1 to 8 workers')
    out,weights = Path(out),Path(weights)
    if digest(BASELINE)!=REFERENCE:
        raise ValueError('Expected D1-Continuous checkpoint 55584d9')
    start = perf_counter()
    counts = {}
    common = dict(before_sha256=REFERENCE,after_sha256=digest(weights),jobs=jobs,
                  numpy=np.__version__,mujoco=mj.__version__)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name,seed,design in [('terrain',terrain.SEED,terrain.cases),('stress',stress.SEED,stress.cases),
                                 ('fresh',SEED,fresh),('standard',None,standard),
                                 ('confirm',CONFIRM,partial(fresh,CONFIRM))]:
            t = perf_counter()
            specs = sorted(design(),key=lambda m:m['case'])
            counts[name] = len(specs)
            if len({m['case'] for m in specs})!=len(specs):
                raise ValueError('Duplicate case')
            tasks = sorted(specs,key=lambda m:-m.get('drive_m',5.)/m['speed'])
            results = {}
            for m,result in zip(tasks,pool.map(pair,((weights,m) for m in tasks)),strict=True):
                results[m['case']] = result
                if len(results)%32==0:
                    print(name,len(results),'/',len(specs),'pairs',flush=True)
            if digest(weights)!=common['after_sha256'] or digest(BASELINE)!=REFERENCE:
                raise ValueError('Policy changed during evaluation')
            save(out/name,name,specs,results,dict(**common,seed=seed,trials=len(specs),
                 episodes=2*len(specs),elapsed_s=perf_counter()-t))
    report = dict(**common,counts=counts,trials=sum(counts.values()),simulations=2*sum(counts.values()),
                  elapsed_s=perf_counter()-start)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=8)
    args = parser.parse_args()
    evaluate(args.out,args.weights,args.jobs)
