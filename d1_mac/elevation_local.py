"""Post-selection comparison on the original two 5 x 5 stall neighborhoods."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .advance_diagnose import measure
from .drive_stall import approaches, PROBES
from .elevation_policy import BASELINE
from .d435_run import digest
from .mixed_eval import write_csv


def check(out,weights,jobs):
    config = json.loads((out/'summary.json').read_text())
    actors = {'before':BASELINE,'map':out/'map.npz','after':weights}
    if any(digest(path)!=config[m+'_sha256'] for m,path in actors.items()):
        raise ValueError('Expected frozen policies from the three-arm evaluation')
    suite = [(i,spec) for i,spec in approaches() if i in PROBES]
    tasks = [(p,m,j,spec) for j,(_,spec) in enumerate(suite) for m,p in actors.items()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(measure,tasks))
    for r in rows:
        r['center'] = suite[r['index']][0]
    report = {}
    for i in PROBES:
        group = report[str(i)] = {}
        for mode in actors:
            sample = [r for r in rows if r['center']==i and r['mode']==mode]
            group[mode] = dict(n=len(sample),active=sum(r['active'] for r in sample),
                               within10=sum(r['hit'] for r in sample),
                               within5=sum(r['hit'] and abs(r['bias'])<=5. for r in sample))
        print(i,group,flush=True)
    write_csv(out/'local.csv',rows)
    (out/'local.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=6)
    args = parser.parse_args()
    check(args.out,args.weights,args.jobs)
