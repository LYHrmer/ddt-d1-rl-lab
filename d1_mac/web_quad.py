"""Compare the packed WASM Summit, initial and learned quad policies, with a depth ablation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from .quad_audit import FINAL, FRESH, digest, summary
from .quad_policy import INIT, KEYS, VERSION
from .quad_world import COURSES, course
from .step_env import R

HERE=Path(__file__).resolve().parent
FILE=HERE/'results/quad/web-policy.json'
ARMS=('summit','initial','no_depth','quad')


def scene(name,seed):
    w=course(name,seed)
    return dict(id=name,seed=seed,goal=w.goal,width=w.width,profile=w.profile,
                pieces=w.pieces,layout=digest(w.pieces))


def evaluate(site,out,jobs,seeds=FINAL,weights=FILE):
    start=perf_counter()
    checksum=hashlib.sha256(weights.read_bytes()).hexdigest()
    controller=site/'controller.json'
    packed=hashlib.sha256(controller.read_bytes()).hexdigest()
    routes=[scene(k,seed) for seed in (0,*seeds) for k in COURSES]
    initial=dict(version=VERSION,parameters=dict(zip(KEYS,INIT.tolist(),strict=True)))
    shared=dict(arms=ARMS,initial=initial,policy=json.loads(weights.read_text()),radius=R,speed=.6)

    def run(batch):
        result=subprocess.run(['node',str(HERE/'test_drive_quad.mjs'),str(site)],
                              input=json.dumps(dict(routes=batch,**shared)),text=True,
                              stdout=subprocess.PIPE,check=True)
        return [json.loads(line) for line in result.stdout.splitlines()]

    # Interleave seeds so workers see the same mix of long and short routes.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        batches=[[r for i,r in enumerate(routes) if (i//4+i%4)%jobs==j] for j in range(jobs)]
        data=[r for batch in pool.map(run,batches) for r in batch]
    groups={}
    for label,default in [('default',True),('independent',False)]:
        cases=[r for r in data if (r['quad']['seed']==0)==default]
        cases.sort(key=lambda r:(r['quad']['seed'],r['quad']['name']))
        stats={}
        for name in COURSES:
            selected=[r for r in cases if r['quad']['name']==name]
            assert len(selected)==(1 if default else len(seeds))
            stats[name]={arm:summary([r[arm] for r in selected]) for arm in ARMS}
            print(label,name,[(k,v['passed'],v['stable']) for k,v in stats[name].items()])
        groups[label]=dict(stats=stats,cases=cases)
    assert checksum==hashlib.sha256(weights.read_bytes()).hexdigest()
    assert packed==hashlib.sha256(controller.read_bytes()).hexdigest()
    report=dict(quad_sha256=checksum,controller_sha256=packed,elapsed_s=perf_counter()-start,
                jobs=jobs,physics_hz=500,sample_hz=50,depth_hz=10,
                columns=dict(summit=9,initial=40,no_depth=0,quad=40),
                wheel_limit_rad_s=dict(summit=34,initial=20,no_depth=20,quad=20),
                stalled='Less than 4 cm progress in 2.5 s',
                stable='Finish, peak |pitch| and |roll| < 12 deg, |yaw| < 15 deg and |y| < 0.20 m',
                groups=groups)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--first',action='store_true',
                        help='Replay the first policy on seeds 43101–43112 using a private site copy')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--jobs',type=int,default=2,choices=range(1,5))
    args=parser.parse_args()
    if args.first:
        first=FILE.with_name('first-policy.json')
        with TemporaryDirectory() as tmp:
            copy=Path(tmp)/'site'
            shutil.copytree(args.site,copy)
            controller=copy/'controller.json'
            config=json.loads(controller.read_text())
            config['quad']=json.loads(first.read_text())
            controller.write_text(json.dumps(config,allow_nan=False,separators=(',',':')))
            evaluate(copy,args.out or FILE.with_name('web-first.json'),args.jobs,FRESH,first)
    else:
        evaluate(args.site,args.out or FILE.with_name('web.json'),args.jobs)
