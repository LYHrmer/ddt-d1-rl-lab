"""Uniform local speed sweep after selection. Rerun both actors on #52101."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from . import support_audit as native, web_support as web

SPEEDS = tuple(i/1000 for i in range(560,641,5))


def pair(task):
    site,platform,v = task
    name,seed = native.TARGETS[0][:2]
    if platform=='web':
        rows = web.simulate(site,[web.scene(name,seed)],v,['old','new'])[0]
    else:
        rows = {arm:native.run(name,seed,v,mode=arm) for arm in ('old','new')}
    assert rows['new']['layout']==rows['old']['layout']
    return rows


def evaluate(site,out,jobs):
    result = {}
    tasks = [(site,p,v) for v in SPEEDS for p in ('mac','web')]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for (_,platform,v),rows in zip(tasks,pool.map(pair,tasks),strict=True):
            result.setdefault(platform,[]).append(rows)
            print(platform,v,*[r['terminal']+('+' if r['stable'] else '') for r in rows.values()],flush=True)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    evaluate(args.site,args.out,args.jobs)
