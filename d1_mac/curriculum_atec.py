"""Evaluate each ATEC tile from rest, and report non-task stress tests separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from .atec_courses import SEQUENCE, EXTRA, build
from .continuous_terrain import RouteFinish
from .curriculum_policy import BASELINE
from .d435_run import digest
from .mixed import START, DT, episode
from .mixed_eval import write_csv
from .robust_env import Perturb
from .timing import TimingDriver
from .timing_eval import Recorder


def cases():
    def case(group,k,name,level=1.,short=False,v=.65,seed=None):
        aux = group=='auxiliary'
        approach = name=='flat_with_bin'
        drive = 5. if approach else 7.5 if short or aux else 23.
        a = 1. if aux else 1.5
        b = 4. if approach else 6.5 if short or aux else 21.5
        return dict(group=group,tile=k,kind=name,short=short,level=level,
                    layout=k if seed is None else seed,seed=41+k%3,speed=v,
                    start=0.,distance=drive,begin_m=a,end_m=b,
                    sensor_seed=263789000+k,scenario='sensor' if group=='challenge' else 'clean')
    for k,name in enumerate(SEQUENCE):
        yield case('task_a',k,name)
    for k,name in enumerate(EXTRA):
        yield case('auxiliary',k,name)
    for k in (2,6,7,10,11,12,13):
        for j,v in enumerate((.50,.64,.775)):
            for group,level in [('short',1.),('challenge',1.20)]:
                yield case(group,3*k+j,SEQUENCE[k],level,True,v,
                           seed=263781000+j if k==2 else k)


def run(task):
    m,mode,weights = task
    world = build(m['kind'],m['layout'],m['level'],m['short'])
    driver = Recorder(TimingDriver(m['seed'],weights,d435=True),mode)
    perturb = Perturb(m['scenario'],m['sensor_seed'])
    audit = partial(RouteFinish,window=(m['begin_m'],m['end_m']))
    row,steps,_ = episode(world,driver,m['speed'],START+round(m['distance']/m['speed']/DT),
                          start=m['start'],audit_type=audit,perturb=perturb)
    driver.annotate(row,steps)
    v = row['traverse_mps']
    bias = None if v is None else (v/m['speed']-1.)*100.
    reached = row['last_wheel_x_m']>m['end_m'] and row['x_end']>=m['distance']*.90
    if m['kind']=='flat_with_bin':
        reached = reached and row['x_end']<5.6
    park = int(row['park_pass'] and reached)
    hit = int(park and bias is not None and abs(bias)<=10.)
    head = driver.driver.lift.handover
    return dict(**m,mode=mode,hit=hit,park=park,reached=int(reached),speed_bias_pct=bias,
                road_ticks=getattr(head,'road_ticks',0),map_plans=len(getattr(head,'plans',[])),
                frames=perturb.frames,drops=perturb.dropped,
                **{k:row[k] for k in ('traverse_mps','traverse_rmse_mps','max_roll_deg',
                  'max_pitch_deg','x_end','last_wheel_x_m','clean','term','stop_peak','rollback_mm',
                  'nonwheel','front_flex_count','rear_flex_count')})


def evaluate(out,weights,jobs,*,baseline=BASELINE):
    if not 1<=jobs<=8:
        raise ValueError('Use 1 to 8 workers')
    out.mkdir(exist_ok=True,parents=True)
    t = perf_counter()
    hashes = [digest(w) for w in (baseline,weights)]
    tasks = [(m,k,w) for m in cases() for k,w in (('before',baseline),('after',weights))]
    tasks.sort(key=lambda t:(not t[0]['kind'].startswith('hf_'),t[0]['short'],-t[0]['distance']))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = []
        for i,item in enumerate(pool.map(run,tasks)):
            rows.append(item)
            if i%16==1:
                print(i+1,'/',len(tasks),'elapsed',round(perf_counter()-t,1),flush=True)
    if hashes!=[digest(w) for w in (baseline,weights)]:
        raise ValueError('Checkpoint changed during test')
    rows.sort(key=lambda r:(r['group'],r['tile'],r['mode']=='after'))
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        if a['mode']!='before' or b['mode']!='after' or any(a[k]!=b[k] for k in tasks[0][0]):
            raise ValueError('Unpaired terrain run')
    write_csv(out/'episodes.csv',rows)
    scores = {}
    for g in ('task_a','short','challenge','auxiliary'):
        totals = scores[g] = {}
        for mode in ('before','after'):
            subset = [r for r in rows if r['group']==g and r['mode']==mode]
            totals[mode] = dict(trials=len(subset),**{k:sum(r[k] for r in subset)
                                for k in ('reached','park','hit')})
        print(g,totals,flush=True)
    meta = dict(before_sha256=hashes[0],after_sha256=hashes[1],groups=scores,
                jobs=jobs,trials=len(tasks)//2,elapsed_s=perf_counter()-t)
    (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    evaluate(args.out,args.weights,args.jobs)
