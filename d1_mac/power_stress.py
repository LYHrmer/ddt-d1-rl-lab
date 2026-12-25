"""Stress the released jump on the P0 anchor points and a separate draw of dynamics."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from random import Random
from statistics import mean
import subprocess
import sys

from .power_eval import RESULT, HERE, FIELDS


def varied(seed=502187):
    rng = Random(seed)
    for i in range(48):
        mass = rng.uniform(.84,1.18)
        yield dict(challenge=f'leapEval{i%24}',pace=rng.uniform(.32,.8),domain=dict(
            mass=mass,inertia=mass*rng.uniform(.95,1.05),mu=rng.uniform(.36,.84),
            damping=rng.uniform(.8,1.2),delay=rng.randint(0,4)))


def measure(task):
    suite,previous = task
    cmd = ['node',str(HERE/'test_nav_cross.mjs'),'--native','--set='+suite]
    if previous:
        cmd.append('--previous')
    stream = subprocess.check_output(cmd,env=dict(os.environ,PYTHON=sys.executable),
                                     input=json.dumps(list(varied())).encode())
    rows = []
    for row in map(json.loads,stream.splitlines()):
        ok = (row['success'] and row['action']=='jump' and row['air']
              and not row['wheelContact'] and row['landing']['count']==1)
        keep = ('challenge','domain','pace','state','action','phase','seconds','pitch','landing')
        rows.append(dict({k:row[k] for k in keep},passed=ok,
                         **{k:row['energy'][k] for k in FIELDS}))
    assert len(rows)==(15 if suite=='stress' else 48)
    print(suite,previous,sum(r['passed'] for r in rows),len(rows),flush=True)
    return rows


def main():
    data = {}
    tasks = [(s,p) for s in ('stress','varied') for p in (True,False)]
    with ThreadPoolExecutor(3) as pool:
        for (s,p),rows in zip(tasks,pool.map(measure,tasks)):
            data.setdefault(s,{})['previous' if p else 'current'] = rows
    for suite,records in data.items():
        matched = []
        for a,b in zip(records['previous'],records['current']):
            assert all(a[k]==b[k] for k in ('challenge','domain','pace'))
            if a['passed'] and b['passed']:
                matched.append((a,b))
        records['matchedCount'] = len(matched)
        records['pairedMeans'] = {k:[mean(pair[j][k] for pair in matched) for j in (0,1)]
                                  for k in (*FIELDS,'seconds')}
        print(suite,records['matchedCount'],records['pairedMeans'])
    (RESULT/'stress.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
