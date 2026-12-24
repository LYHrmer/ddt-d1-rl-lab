"""Pair archived Quad, contacts disabled and deployed Traction on a Pages build.

python -m d1_mac.web_traction .mac-cache/site --jobs 2
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

from .quad_audit import FINAL
from .quad_world import COURSES
from .step_env import R
from .traction_audit import ARMS,FRESH,summarize
from .web_quad import HERE,scene

OUTPUT=HERE/'results/traction'
POLICY=OUTPUT/'web-policy.json'
QUAD=HERE/'results/quad/web-policy.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(site):
    return dict(quad_sha256=sha(QUAD),traction_sha256=sha(POLICY),
                controller_sha256=sha(site/'controller.json'))


def evaluate(site,out,jobs,paired=False):
    start=perf_counter()
    checks=hashes(site)
    arms=('old','new') if paired else ARMS
    args=dict(arms=arms,speed=.6,radius=R,policy=json.loads(QUAD.read_text()),
              traction=json.loads(POLICY.read_text()))
    def run(routes):
        completed=subprocess.run(['node',str(HERE/'test_drive_quad.mjs'),str(site)],
                                 input=json.dumps(dict(routes=routes,**args)),
                                 check=True,text=True,stdout=subprocess.PIPE)
        return [json.loads(row) for row in completed.stdout.splitlines()]

    groups={}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name,seeds in [('default',[0]),('regression',FINAL),('independent',FRESH)]:
            routes=[scene(k,i) for i in seeds for k in COURSES]
            # Spread the long combined routes over all workers.
            batches=[[] for _ in range(jobs)]
            for n,route in enumerate(routes):
                batches[(n//len(COURSES)+n%len(COURSES))%jobs].append(route)
            rows=[r for result in pool.map(run,[b for b in batches if b]) for r in result]
            rows.sort(key=lambda row:(row['new']['seed'],row['new']['name']))
            if len(rows)!=len(routes) or {(r['new']['name'],r['new']['seed']) for r in rows}!={
                    (r['id'],r['seed']) for r in routes}:
                raise ValueError('Incomplete route set')
            for row in rows:
                if len({r['layout'] for r in row.values()})!=1:
                    raise ValueError('Mismatched layouts')
                if any(row[arm]['rear_updates'] for arm in arms if arm!='new'):
                    raise ValueError('Disabled contact feedback changed rear heights')
            stats={}
            for k in (*COURSES,'total'):
                batch=[r for r in rows if k=='total' or r['new']['name']==k]
                stats[k]={a:summarize([r[a] for r in batch]) for a in arms}
            groups[name]=dict(stats=stats,cases=rows)
            print(name,[(k,v['passed'],v['stable'],v['early'],v['targets'])
                        for k,v in stats['total'].items()],round(perf_counter()-start,2),flush=True)
    if hashes(site)!=checks:
        raise ValueError('Controller changed during evaluation')
    report=dict(**checks,jobs=jobs,elapsed_s=perf_counter()-start,physics_hz=500,sample_hz=50,
                depth_hz=10,columns={a:40 for a in arms},wheel_limit_rad_s=20,
                stalled='Less than 4 cm progress in 2.5 s',
                stable='Finish, peak |pitch| and |roll| < 12 deg, |yaw| < 15 deg and |y| < 0.20 m',
                slip='Per-run normal force weighted RMS relative lateral velocity at wheel contacts '
                     'in the stone section (x from 1.55 to 6.95 m), sampled at 50 Hz',
                groups=groups)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=2)
    parser.add_argument('--paired',action='store_true',help='Only run the archived and current policies')
    parser.add_argument('--out',type=Path,default=OUTPUT/'web.json')
    args=parser.parse_args()
    evaluate(args.site,args.out,args.jobs,args.paired)
