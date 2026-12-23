"""Post-freeze intervention on the #6082 geometry at the original and 50 new starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .d435_run import digest
from .mixed_eval import write_csv
from .robust_env import run_episode
from .transfer_audit import BASELINE, cases, get_case
from .transfer_train import HandoverAudit, exchange
from .transfer_policy import SIZE

ARMS = ('before','wheel','plan','after')


def run(task):
    path,mode,m = task
    def configure(d):
        if mode in ('wheel','plan'):
            w = np.zeros(SIZE)
            if mode=='wheel':
                w[40:48] = d.lift.drive.ravel()
            else:
                w[:40] = d.lift.plans.ravel()
            d.lift.set_weight(w)
    r,steps,_ = run_episode(path,m['seed'],m['speed'],m['start'],scenario='terrain',
                            noise_seed=m['noise_seed'],audit_type=HandoverAudit,configure=configure)
    step = steps[1]
    gap,front,rear = exchange(r['tread'],step)
    start = step['rear_flex_ms']
    dx = None
    if gap is not None:
        a,b = r['positions'][start+20],r['positions'][start+200]
        dx = 1000.*(b[0]-a[0])
    v = r['traverse_mps']
    hit = int(r['active_pass'] and v is not None and abs(v/m['speed']-1.)<=.1)
    return dict(case=m['case'],mode=mode,speed=m['speed'],start=m['start'],actual=v,
                active=r['active_pass'],hit=hit,uncrossed=next((s['step'] for s in steps if not s['crossed']),None),
                gap_ms=gap,front_tread_ns=front,rear_tread_ns=rear,dx_mm=dx,
                front3_jx_ns=r['front3_jx_ns'],rear2_jz_ns=step['rear_upward_impulse_ns'],
                rear2_clear_mm=step['rear_edge_mm'])


def controls(out,weights,jobs):
    out.mkdir(exist_ok=True,parents=True)
    group = [get_case('old_terrain',6082),*cases('local_terrain')]
    if any(m['speed']>.55 or m['scenario']!='terrain' for m in group):
        raise ValueError('This comparison uses the low-speed coefficients only')
    report = dict(before_sha256=digest(BASELINE),after_sha256=digest(weights))
    tasks = [(BASELINE if mode=='before' else weights,mode,m) for m in group for mode in ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(run,tasks))
    for mode in ARMS:
        original,*other = [r for r in rows if r['mode']==mode]
        windows = [r for r in other if r['gap_ms'] is not None]
        report[mode] = dict(original=original,n=len(other),active=sum(r['active'] for r in other),
                            hit=sum(r['hit'] for r in other),complete_windows=len(windows))
        for key in ('gap_ms','front_tread_ns','rear_tread_ns','dx_mm','front3_jx_ns','rear2_jz_ns'):
            report[mode][key] = float(np.mean([r[key] for r in windows])) if windows else None
        print(mode,report[mode]['hit'],len(windows),report[mode]['gap_ms'],report[mode]['dx_mm'])
    write_csv(out/'controls.csv',rows)
    (out/'controls.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    controls(args.out,args.weights,args.jobs)
