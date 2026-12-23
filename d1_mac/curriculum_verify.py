"""Replay the selected composite weights and isolate the new map channels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np

from .curriculum_refine import SEED, validation, measure
from .curriculum_rollout import scene
from .curriculum_policy import CorridorMap
from .d435_run import digest
from .efficient_rollout import begin
from .mixed_eval import write_csv
from .timing import TimingDriver


class MaskedCorridor(CorridorMap):
    """Retain D435 fusion, legacy patches and faces. Hide only new features."""
    def summarize_grid(self):
        self.field = None
        self.scan_tick = -1
        self.road.fill(0.)


def driver(path,mode,seed):
    actor = TimingDriver(seed,path,d435=True)
    if mode=='masked':
        actor.map = actor.lift.terrain = actor.lift.prior.terrain = MaskedCorridor()
    return actor


def check(task):
    path,m = task
    world,audit,drive = scene(m)
    results = []
    for mode in ('masked','selected'):
        run = begin(m,audit,world=world,drive_m=drive,template=partial(driver,path,mode))
        r = measure(run,m,drive)
        head = run.driver.driver.lift.handover
        results.append(dict(**m,mode=mode,**r,grid_plans=len(head.plans),road_ticks=head.road_ticks))
    return results


def verify(out,path,jobs):
    source = digest(path)
    rows = []
    specs = list(validation(np.random.default_rng(SEED+1)))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for pair in pool.map(check,[(path,m) for m in specs]):
            rows.extend(pair)
    if source!=digest(path) or any(r['grid_plans'] or r['road_ticks'] for r in rows if r['mode']=='masked'):
        raise ValueError('Invalid masked grid evaluation')
    summary = {}
    for k in ('medium','mid','high','variable','roads','all'):
        part = summary[k] = {}
        for mode in ('masked','selected'):
            group = [r for r in rows if r['mode']==mode and
                     (k=='all' or (not r['heights'] if k=='roads' else r['group']==k))]
            part[mode] = dict(n=len(group),hit=sum(r['hit'] for r in group),
                              park=sum(r['park'] for r in group),
                              mean_progress=float(np.mean([r['progress'] for r in group])))
        print(k,part['masked']['hit'],part['selected']['hit'],'/',part['selected']['n'],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'episodes.csv',rows)
    report = dict(after_sha256=source,seed=SEED+1,groups=summary)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    verify(args.out,args.weights,args.jobs)
