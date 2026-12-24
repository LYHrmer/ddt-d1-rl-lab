"""Compare both fitted stages on the same untouched Mac layouts after selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from .quad_audit import run,summary,FINAL
from .quad_policy import load
from .quad_world import COURSES


def trial(task):
    name,seed,path=task
    return run(name,seed,weights=load(path))


def compare(first,report,out,jobs):
    final=json.loads(report.read_text())['groups']['independent']['cases']
    design=[(r['quad']['name'],r['quad']['seed'],first) for r in final]
    if len(design)!=len(COURSES)*len(FINAL) or {(k,i) for k,i,_ in design}!={(k,i) for k in COURSES for i in FINAL}:
        raise ValueError('Expected complete final evaluation')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        start=list(pool.map(trial,design))
    if any(a['layout']!=b['quad']['layout'] for a,b in zip(start,final,strict=True)):
        raise ValueError('Course mismatch')
    result=dict(first_sha256=hashlib.sha256(first.read_bytes()).hexdigest(),
                report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                first=summary(start),second=summary([r['quad'] for r in final]),first_cases=start)
    out.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print(result['first'],result['second'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    compare(args.first,args.report,args.out,args.jobs)
