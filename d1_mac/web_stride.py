"""Re-run the browser Stride vs archived Relay in the published WASM simulation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from time import perf_counter

from .quad_world import COURSES
from .relay_audit import summarize,speed_changes
from .web_quad import HERE,R,scene
from .web_traction import QUAD,POLICY,sha

RELAY=HERE/'results/relay/web-policy.json'
OUT=HERE/'results/stride'
FILE=OUT/'web-policy.json'
BASE=RELAY.with_name('web.json')


def simulate(site,routes,speed,arms,options=None,*,env=None,switches=()):
    request=dict(routes=routes,speed=speed,radius=R,arms=arms,
                 relay=json.loads(RELAY.read_text()),switches=switches,policy=json.loads(QUAD.read_text()),traction=json.loads(POLICY.read_text()))
    if options is None:
        request.update(stride=json.loads(FILE.read_text()))
    else:
        request.update(options=options,searchStride=True)
    proc=subprocess.run(['node',str(HERE/'test_drive_quad.mjs'),str(site)],
                        input=json.dumps(request),text=True,stdout=subprocess.PIPE,check=True,env=env)
    return [json.loads(s) for s in proc.stdout.splitlines()]


def evaluate(site,out,jobs):
    start=perf_counter()
    hashes=lambda:dict(quad_sha256=sha(QUAD),traction_sha256=sha(POLICY),archive_sha256=sha(BASE),
                       relay_sha256=sha(RELAY),stride_sha256=sha(FILE),controller_sha256=sha(site/'controller.json'))
    frozen=hashes()
    archive=json.loads(BASE.read_bytes())
    if any(frozen[k]!=archive[k] for k in ('traction_sha256','quad_sha256','relay_sha256')):
        raise RuntimeError('Wrong browser baseline')
    prev={(r['name'],r['seed'],r['speed']):r for group in archive['groups'].values()
          for case in group['cases'] for r in (case['new'],)}
    schedule={'default':[0], 'speed':[43202], 'regression':range(44101,44113),
              'repeat':range(46101,46113), 'previous':range(48101,48113),
              'independent':range(50101,50113)}
    groups={}
    reused=0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for label,seeds in schedule.items():
            cases=[]
            routes=[scene(k,i) for i in seeds for k in COURSES]
            for speed in ((.52,.68) if label=='speed' else (.60,)):
                work=[[] for _ in range(jobs)]
                for i,r in enumerate(routes):
                    key=(r['id'],r['seed'],speed)
                    replay=key not in prev or r['seed'] in (0,48108)
                    work[(i%4+i//4)%jobs].append((r,replay))
                def trial(batch):
                    results=[]
                    for replay in (True,False):
                        batch_routes=[r for r,check in batch if check==replay]
                        if not batch_routes:
                            continue
                        arms=['old','new'] if replay else ['new']
                        results.extend(simulate(site,batch_routes,speed,arms))
                    return results
                rows=[d for b in pool.map(trial,work) for d in b]
                keys={(r['id'],r['seed'],speed) for r in routes}
                for row in rows:
                    r=row['new']
                    key=(r['name'],r['seed'],r['speed'])
                    keys.remove(key)
                    if 'old' not in row:
                        reused+=1
                        row['old']=prev[key]
                    elif key in prev and row['old']!=prev[key]:
                        raise RuntimeError(('Changed legacy trace',key))
                    if row['old']['layout']!=r['layout']:
                        raise RuntimeError('Layout mismatch')
                if keys:
                    raise RuntimeError('Missing trials')
                cases.extend(sorted(rows,key=lambda x:(x['new']['seed'],x['new']['name'])))
            stats={k:{a:summarize([r[a] for r in cases if k=='total' or r[a]['name']==k])
                      for a in ('old','new')} for k in (*COURSES,'total')}
            groups[label]=dict(cases=cases,stats=stats)
            print(label,[(k,v['passed'],v['stable'],v['early'],v['targets'],v['rear_early'])
                         for k,v in stats['total'].items()],round(perf_counter()-start,2),flush=True)
        scheduled=[('quad_split',s,v) for s in (43202,48130,48131) for v in (.52,.68)]
        def switch(trial):
            name,seed,speed=trial
            pair,=simulate(site,[scene(name,seed)],speed,['old','new'],switches=speed_changes(speed))
            return pair
        cases=list(pool.map(switch,scheduled))
        stats={a:summarize([pair[a] for pair in cases]) for a in ('old','new')}
        groups['switches']=dict(cases=cases,stats={'quad_split':stats,'total':stats})
    if hashes()!=frozen:
        raise RuntimeError('Weights or layout changed during the evaluation')
    report=dict(**frozen,groups=groups,jobs=jobs,elapsed_s=perf_counter()-start,archived_old=reused,
                physics_hz=500,sample_hz=50,depth_hz=10,columns=40,wheel_limit_rad_s=20,
                stable=archive['stable'],slip=archive['slip'],stalled=archive['stalled'])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--out',type=Path,default=OUT/'web.json')
    parser.add_argument('--jobs',type=int,choices=range(1,5),default=4)
    args=parser.parse_args()
    evaluate(args.site,args.out,args.jobs)
