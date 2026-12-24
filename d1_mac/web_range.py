"""Re-run the browser Range vs archived Support in the published WASM simulation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from time import perf_counter

from .relay_audit import summarize
from .tempo_audit import changes as cross_changes
from .web_quad import HERE,R,scene
from .web_traction import QUAD,POLICY,sha

RELAY=HERE/'results/relay/web-policy.json'
STRIDE=HERE/'results/stride/web-policy.json'
TEMPO=HERE/'results/tempo/web-policy.json'
SUPPORT=HERE/'results/support/web-policy.json'
OUT=HERE/'results/range'
FILE=OUT/'web-policy.json'
BASE=SUPPORT.with_name('web.json')


def simulate(site,routes,speed,arms,options=None,*,env=None,switches=()):
    request=dict(routes=routes,speed=speed,radius=R,arms=arms,
                 support=json.loads(SUPPORT.read_text()),tempo=json.loads(TEMPO.read_text()),stride=json.loads(STRIDE.read_text()),relay=json.loads(RELAY.read_text()),switches=switches,policy=json.loads(QUAD.read_text()),traction=json.loads(POLICY.read_text()))
    if options is None:
        request.update(range=json.loads(FILE.read_text()))
    else:
        request.update(options=options,searchRange=True)
    proc=subprocess.run(['node',str(HERE/'test_drive_quad.mjs'),str(site)],
                        input=json.dumps(request),text=True,stdout=subprocess.PIPE,check=True,env=env)
    return [json.loads(s) for s in proc.stdout.splitlines()]


def checks(site):
    return dict(quad_sha256=sha(QUAD), traction_sha256=sha(POLICY), relay_sha256=sha(RELAY),
                stride_sha256=sha(STRIDE), tempo_sha256=sha(TEMPO), support_sha256=sha(SUPPORT),range_sha256=sha(FILE), archive_sha256=sha(BASE),
                controller_sha256=sha(site/'controller.json'))


def schedules():
    from .web_support import schedules as previous
    from .quad_world import COURSES
    yield from previous()
    yield 'novel', [(name,k,.60,()) for k in range(56101,56113) for name in COURSES]
    clock = (2.56,5.74,9.12,11.70,16.04,20.76,26.84)
    yield 'generalize', [(n,k,v,cross_changes(v,other,clock))
                         for k in range(56121,56125) for n in ('quad_cross','quad_split')
                         for v,other in ((.64,.55),(.55,.64))]


def key(row):
    return row['name'],row['seed'],row['speed'],tuple(map(tuple,row.get('switches',())))


def evaluate(site,out,jobs,full=False):
    start = perf_counter()
    frozen = checks(site)
    archive = json.loads(BASE.read_bytes())
    if any(frozen[k]!=archive[k] for k in ('quad_sha256','traction_sha256','relay_sha256','stride_sha256','tempo_sha256','support_sha256')):
        raise RuntimeError('Wrong Support baseline')
    prev = {key(c['new']):c['new'] for group in archive['groups'].values() for c in group['cases']}
    groups = {}
    reused = constant = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for label, cases in schedules():
            records = {}
            batches = {}
            for name,seed,speed,switches in cases:
                k = (name,seed,speed,switches)
                # Range calls Support unchanged until the first speed transition.
                # Replay every unseen layout on both arms, even at constant speed.
                if not full and not switches and k in prev:
                    records[k] = dict(old=prev[k],new=prev[k])
                    constant += 1
                    reused += 1
                    continue
                replay = full or k not in prev or seed in (52124,54122,54123)
                batch = batches.setdefault((speed,switches,replay),[])
                batch.append(scene(name,seed))
                reused += int(not replay)

            def trial(batch):
                (speed,switches,replay),routes = batch
                return simulate(site,routes,speed,['old','new'] if replay else ['new'],switches=switches)
            tasks = []
            for request,routes in batches.items():
                # Spread the longer compound routes across the workers.
                work = [[] for _ in range(jobs)]
                for i,route in enumerate(routes):
                    work[(i%4+i//4)%jobs].append(route)
                tasks.extend((request,chunk) for chunk in work if chunk)
            for batch in pool.map(trial,tasks):
                for pair in batch:
                    k = key(pair['new'])
                    if 'old' not in pair:
                        pair['old'] = prev[k]
                    elif k in prev and pair['old'] != prev[k]:
                        raise RuntimeError(('Changed legacy trace',k))
                    if not k[3] and pair["new"]!=pair["old"]:
                        raise RuntimeError(("Changed constant-speed trace",k))
                    if k in records or k!=key(pair['old']) or pair['old']['layout']!=pair['new']['layout']:
                        raise ValueError(('Mismatched trial',k))
                    records[k] = pair
            if set(records)!=set(cases):
                raise RuntimeError(('Missing or unexpected trials',label))
            rows = [records[k] for k in cases]
            names = sorted({k[0] for k in cases})
            stats = {n:{arm:summarize([r[arm] for r in rows if n=='total' or r[arm]['name']==n])
                        for arm in ('old','new')} for n in (*names,'total')}
            groups[label] = dict(cases=rows,stats=stats)
            print(label,[(k,v['passed'],v['stable'],v['early'],v['targets'],v['rear_early'])
                         for k,v in stats['total'].items()],round(perf_counter()-start,2),flush=True)
    if checks(site)!=frozen:
        raise RuntimeError('Weights or controller changed during the evaluation')
    report = dict(**frozen,groups=groups,jobs=jobs,elapsed_s=perf_counter()-start,archived_old=reused,archived_constant=constant,
                  physics_hz=500,sample_hz=50,depth_hz=10,columns=40,wheel_limit_rad_s=20,
                  stable=archive['stable'],slip=archive['slip'],stalled=archive['stalled'])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--out',type=Path,default=OUT/'web.json')
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=4)
    parser.add_argument('--full',action='store_true',help='Replay both arms including archived constant runs')
    args=parser.parse_args()
    evaluate(args.site,args.out,args.jobs,args.full)
