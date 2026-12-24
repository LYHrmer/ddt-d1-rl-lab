"""Run fixed-command WASM trials over the old grid and unseen half-intervals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from . import web_flow
from .range_audit import OFFSET, SPEEDS

INTERLEAVED = tuple(i/100000 for i in range(56125,64000,250))
ARCHIVE = web_flow.BASE.with_name('web-approach.json')
GRIDS = dict(approach=SPEEDS, offset=OFFSET, interleaved=INTERLEAVED)


def evaluate(site,out,jobs):
    start = perf_counter()
    frozen = web_flow.checks(site)
    route = web_flow.scene('quad_cross',52101)
    baseline = json.loads(ARCHIVE.read_bytes())
    previous = {pair['new']['speed']:pair['new'] for name in ('approach','offset')
                for pair in baseline[name]}

    def trial(v):
        pair, = web_flow.simulate(site,[route],v,['old','new'])
        case = ('quad_cross',52101,v,())
        if v in previous and previous[v]!=pair['old']:
            raise ValueError(('Changed Range reference',v))
        for row in pair.values():
            if web_flow.key(row)!=case or row['layout']!=route['layout']:
                raise ValueError(('Mismatched approaches',v))
        return pair

    report = {}
    with ThreadPoolExecutor(jobs) as pool:
        for name,grid in GRIDS.items():
            rows = report[name] = list(pool.map(trial,grid))
            for arm in ('old','new'):
                stats = web_flow.summarize([p[arm] for p in rows])
                print(name,arm,[(k,stats[k]) for k in ('n','stable','early','rear_early')],flush=True)
    if frozen!=web_flow.checks(site):
        raise ValueError('Controller changed during verification')
    report.update(**frozen,approach_sha256=web_flow.sha(ARCHIVE),jobs=jobs,elapsed_s=perf_counter()-start)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',type=Path)
    p.add_argument('--out',type=Path,default=web_flow.OUT/'web-approach.json')
    p.add_argument('--jobs',type=int,choices=range(1,9),default=4)
    args=p.parse_args()
    evaluate(args.site,args.out,args.jobs)
