"""Reproduce the browser candidate screen using the two archived native CEM pools.

python -m d1_mac.web_traction_selection SITE --jobs 2
python -m d1_mac.web_traction_selection SITE --check
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .traction_policy import save
from .web_quad import COURSES,HERE,R,scene
from .web_traction import OUTPUT,QUAD,sha

STRESS=('quad_cross',44112)
EXTRA=(2,3,9)  # Secondary diagnostic runs from the first screen, excluded from ranking.


def compact(row):
    return {k:v for k,v in row.items() if k not in ('events','slide_mm','peak_flex')}


def rank(rows):
    candidates=[]
    for row in rows:
        if not row['stress']['passed']:
            continue
        runs=[row['stress'],*row['default']]
        if len(runs)!=5 or {r['name'] for r in runs[1:]}!=set(COURSES):
            raise ValueError('Incomplete default screen')
        row['stable_all']=all(r['stable'] for r in runs)
        row['mean_stone_slip_mps']=mean(r['slip_rms_mps'] for r in runs if r['slip_rms_mps'] is not None)
        if row['stable_all']:
            candidates.append(row)
    return min(candidates,key=lambda r:r['mean_stone_slip_mps'])


def report(site,first,dense,refine,extra):
    best=rank(refine)
    return dict(physics='MuJoCo WASM',physics_hz=500,sample_hz=50,depth_hz=10,speed=.60,columns=40,
                controller_sha256=sha(site/'controller.json'),traction_sha256=best['sha256'],
                pool='Mac and WASM share the training candidate pool. Selection is separate for the 40-column web camera.',
                selection='Evaluate refinement candidates 1 to 10 on the known hard layout quad_cross #44112, '
                          'then finishers on all four default routes. Among candidates stable on all five, '
                          'minimize average force-weighted lateral wheel slip RMS on the three rock sections.',
                held_out='The independent 46101..46112 partition is excluded from selection.',
                chosen=dict(member=best['member'],stage='refine',mean_stone_slip_mps=best['mean_stone_slip_mps']),
                refine=refine,first=first,exploratory_80_columns=dense,first_extra_checks=extra)


def pool(stage):
    with np.load(OUTPUT/stage/'search.npz',allow_pickle=False) as data:
        return data['options']


def check(site,path):
    data=json.loads(path.read_text())
    with TemporaryDirectory() as tmp:
        policy=Path(tmp)/'policy.json'
        for stage,key in [('fit','first'),('fit','exploratory_80_columns'),('refine','refine')]:
            candidates=pool(stage)
            assert [r['member'] for r in data[key]]==list(range(1,len(candidates)))
            for row in data[key]:
                save(policy,candidates[row['member']])
                assert sha(policy)==row['sha256']
                assert (row['stress']['name'],row['stress']['seed'])==STRESS
                assert all(r['seed']==0 for r in row.get('default',[]))
        expected=report(site,data['first'],data['exploratory_80_columns'],data['refine'],data['first_extra_checks'])
        assert expected==json.loads(path.read_text())
        assert expected['traction_sha256']==sha(OUTPUT/'web-policy.json')
    print(data['chosen'])


def screen(site,dest,jobs):
    defaults=[scene(name,0) for name in COURSES]
    stress=scene(*STRESS)
    extra=[scene(name,45243) for name in COURSES]
    def trial(task):
        stage,i,parameters,columns=task
        with TemporaryDirectory() as tmp:
            copy=Path(tmp)/'site'
            shutil.copytree(site,copy)
            policy=Path(tmp)/'policy.json'
            save(policy,parameters)
            cfg=copy/'controller.json'
            weights=json.loads(cfg.read_text())
            weights['traction']=json.loads(policy.read_text())
            cfg.write_text(json.dumps(weights,separators=(',',':')))
            if columns==80:
                # Exploratory camera only, isolated from the deployed client.
                wasm=copy/'drive_wasm.js'
                code=wasm.read_text()
                pattern='Array.from({length:40},(_,i)=>16*i)'
                if code.count(pattern)!=1:
                    raise ValueError('Expected a 40-column camera in the Pages build')
                wasm.write_text(code.replace(pattern,'Array.from({length:80},(_,i)=>8*i)'))

            def run(routes):
                args=dict(arms=['new'],speed=.6,radius=R,policy=json.loads(QUAD.read_text()),
                          traction=weights['traction'],routes=routes)
                proc=subprocess.run(['node',str(HERE/'test_drive_quad.mjs'),str(copy)],
                                    input=json.dumps(args),text=True,stdout=subprocess.PIPE,check=True)
                return [compact(json.loads(s)['new']) for s in proc.stdout.splitlines()]

            row=dict(member=i,sha256=sha(policy),stress=run([stress])[0])
            diagnostic=None
            if stage=='refine' and row['stress']['passed']:
                row['default']=run(defaults)
            if stage=='fit' and columns==40 and i in EXTRA:
                diagnostic=run(defaults+extra)
            return row,diagnostic

    with ThreadPoolExecutor(max_workers=jobs) as workers:
        def batch(stage,columns):
            options=pool(stage)
            return list(workers.map(trial,[(stage,i,options[i],columns) for i in range(1,len(options))]))
        base=batch('fit',40)
        partial={str(i['member']):cases for i,cases in base if cases is not None}
        data=report(site,[i for i,_ in base],[i for i,_ in batch('fit',80)],
                    [i for i,_ in batch('refine',40)],partial)
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    print(data['chosen'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--jobs',type=int,choices=range(1,5),default=2)
    parser.add_argument('--out',type=Path,default=OUTPUT/'web-selection.json')
    parser.add_argument('--check',action='store_true',help='Check stored candidate and release hashes')
    args=parser.parse_args()
    if args.check:
        check(args.site,args.out)
    else:
        screen(args.site,args.out,args.jobs)
