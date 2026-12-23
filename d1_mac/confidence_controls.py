"""Interventions at fixed weights on the #6350 geometry and paired nearby starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .confidence_audit import BASELINE, LOCAL, cases, get_case
from .confidence_train import TargetAudit, measure
from .d435_run import digest
from .mixed_eval import write_csv
from .robust_env import run_episode

ARMS = ('before','no_plan','no_quality','no_speed','after')


def mask(driver,mode):
    if mode=='no_plan':
        driver.lift.plan_weights = np.zeros_like(driver.lift.plan_weights)
    elif mode=='no_quality':
        # Zero drift and uncertainty before feature construction, including interactions.
        driver.map.uncertainty = lambda d:(0.,0.,0.)
    elif mode=='no_speed':
        driver.lift.velocity = np.zeros_like(driver.lift.velocity)
    elif mode not in ('before','after'):
        raise ValueError(mode)


def run(task):
    weights,mode,m = task
    row,steps,_ = run_episode(weights,m['seed'],m['speed'],m['start'],scenario=m['scenario'],
        noise_seed=m['noise_seed'],sensor_seed=m['sensor_seed'],audit_type=TargetAudit,
        configure=lambda d:mask(d,mode))
    r = measure(row,steps,m['speed'])
    return dict(suite=m['suite'],case=m['case'],mode=mode,speed=m['speed'],start=m['start'],
                sensor_seed=m['sensor_seed'],active=r['active'],hit=r['hit'],bias=r['bias'],
                strict=int(r['hit'] and abs(r['bias'])<=5.),
                uncrossed=next((s['step'] for s in steps if not s['crossed']),None),
                target_gap_ms=r['gap3_ms'],front_ns=r['target_front_ns'],rear_ns=r['target_rear_ns'],
                dx_mm=r['third_dx_mm'],jx4_ns=r['jx4'],rear3_mm=steps[2]['rear_edge_mm'])


def summarize(rows):
    results = {}
    common = set.intersection(*({r['case'] for r in rows if r['mode']==mode and r['hit']}
                                for mode in ARMS))
    for mode in ARMS:
        group = [r for r in rows if r['mode']==mode]
        paired = [r for r in group if r['case'] in common]
        mean = lambda k:float(np.mean([r[k] for r in paired])) if paired else None
        results[mode] = dict(total=len(group),hit=sum(r['hit'] for r in group),
            strict=sum(r['strict'] for r in group),third=sum(r['uncrossed']==3 for r in group),
            common=len(paired),gap_ms=mean('target_gap_ms'),dx_mm=mean('dx_mm'),
            abs_bias_pct=float(np.mean([abs(r['bias']) for r in paired])) if paired else None)
    return results


def controls(out,weights,jobs):
    out.mkdir(exist_ok=True,parents=True)
    group = [get_case('prior_combined',6350),*(m for s in LOCAL for m in cases(s))]
    tasks = [(BASELINE if mode=='before' else weights,mode,m) for m in group for mode in ARMS]
    report = dict(before_sha256=digest(BASELINE),after_sha256=digest(weights))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(run,tasks))
    if report['before_sha256']!=digest(BASELINE) or report['after_sha256']!=digest(weights):
        raise RuntimeError('Policy changed during intervention')
    report['original'] = {r['mode']:r for r in rows if r['case']==6350}
    for suite in LOCAL:
        report[suite] = summarize([r for r in rows if r['suite']==suite])
        print(suite,report[suite])
    write_csv(out/'controls.csv',rows)
    (out/'controls.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    controls(args.out,args.weights,args.jobs)
