"""Localize two historical failures after freezing the policy. No model selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .advance_diagnose import measure
from .drive_audit import BASELINE, cases
from .d435_run import digest
from .mixed_eval import write_csv

PROBES = (4706,5453)


def approaches():
    history = dict(cases(True))
    for case in PROBES:
        _,speed,_,seed,x = history[case]
        yield case, ('mid',seed,speed,x)
    # Keep the two local grids separate from the regular 75 trials.
    for seed in (41,42,43):
        for speed in (.609,.611,.613,.615,.617):
            for distance in (1.87,1.88,1.89,1.90,1.91):
                yield None, ('mid',seed,speed,2.-distance)

    for case in PROBES:
        _,speed,_,seed,x = history[case]
        for dv in (-.001,-.0005,0.,.0005,.001):
            for dx in (-.003,-.001,0.,.001,.003):
                if dv or dx:
                    yield case, ('mid',seed,speed+dv,x+dx)


def diagnose(out,weights,jobs):
    report = json.loads((out/'regression/summary.json').read_text())
    arms = [(BASELINE,'before'),(weights,'after')]
    suite = list(approaches())
    for path,mode in arms:
        if digest(path)!=report[mode+'_sha256']:
            raise ValueError('Unexpected policy for historical replay')
    tasks = [(path,mode,i,s) for i,(_,s) in enumerate(suite) for path,mode in arms]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(measure,tasks))
    for r in rows:
        r['case'] = suite[r['index']][0]
        r['distance_m'] = 2.-r['x']
        r['suite'] = 'original' if r['index'] < len(PROBES) else 'local' if r['case'] else 'regular'
    write_csv(out/'stall.csv',rows)
    for case,(_,seed,v,x) in suite[:len(PROBES)]:
        demo = json.loads((out/'cases.json').read_text())
        demo['mid'] = dict(case=case,seed=seed,speed=v,x=x)
        (out/f'case{case}.json').write_text(json.dumps(demo,indent=2)+'\n')
    for _,mode in arms:
        for case in PROBES:
            part = [r for r in rows if r['mode']==mode and r['case']==case]
            print(mode,case,len(part),sum(r['active'] for r in part),sum(r['hit'] for r in part))
        for seed in (41,42,43):
            part = [r for r in rows if r['mode']==mode and not r['case'] and r['seed']==seed]
            print(mode,seed,len(part),sum(r['active'] for r in part),sum(r['hit'] for r in part))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=6)
    args = parser.parse_args()
    diagnose(args.out,args.weights,args.jobs)
