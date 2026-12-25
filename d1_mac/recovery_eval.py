"""Paired D435/PPO navigation, full-body clearance audit and optional OEM replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from .jump_score import audit
from .power_stress import varied
from .power_eval import HERE

OUT = HERE/'results/jump_recovery'


def run(site,suite,old,engine='native',rows=None,baseline=None):
    cmd = ['node',str(HERE/'test_nav_cross.mjs'),str(site),'--set='+suite]
    if baseline=='recovery':
        cmd.append('--recoveryBaseline')
    elif old:
        cmd.append('--powerBaseline')
    if engine=='native':
        cmd += ['--native','--trace']
    data = json.dumps(rows).encode() if rows else None
    return list(map(json.loads,subprocess.check_output(cmd,input=data,
                     env=dict(os.environ,PYTHON=sys.executable)).splitlines()))


def summary(records):
    good = [r for r in records if r['passed']]
    result = dict(passed=len(good),total=len(records),
                  settled=sum(r['settleS']<.4 for r in good))
    for key in ('tiltDeg','settleS','batteryJ','peakW','peak100W','seconds','bodyGapM','wheelGapM'):
        vals = [r[key] for r in good if key in r]
        if vals:
            result[key] = dict(mean=mean(vals),worst=min(vals) if key.endswith('GapM') else max(vals))
    return result


def measure(task):
    site,engine,label,old = task
    rows = list(varied(830479 if label=='fresh' else 502187)) if label in ('fresh','varied') else None
    runs = run(site,'varied' if rows else label,old,engine,rows,None if old else 'recovery')
    assert len(runs)==dict(fresh=48,varied=48,eval=24,stress=15)[label]
    results = []
    for row in runs:
        passed = (row['success'] and row['action']=='jump' and row['air'] and
                  not row['wheelContact'] and row['landing']['count']==1)
        record = dict(passed=passed,**{k:row[k] for k in ('challenge','pace','state','action','seconds')},
                      domain=row.get('domain',{}),**row['landing'],
                      **{k:row['energy'][k] for k in ('batteryJ','peakW','peak100W','overloadJ')})
        if engine=='native' and passed:
            report = audit(row)
            assert abs(report['bodyGapM']-record['bodyGapM'])<1e-6
            record.update({k:report[k] for k in ('bodyGapM','wheelGapM','closestPart','flightS','peakPitchDeg')})
        results.append(record)
    stats = summary(results)
    print(engine,label,'before' if old else 'after',stats,flush=True)
    return dict(summary=stats,rows=results)


def film(site,folder,second):
    folder.mkdir(exist_ok=True,parents=True)
    rows = [dict(challenge='leap',pace=.55,domain={}),second]
    for old,name in ((True,'old'),(False,'new')):
        with (folder/f'jump_{name}.json').open('w') as dest:
            for row in run(site,'varied',old,rows=rows,baseline=None if old else 'recovery'):
                frames = []
                report = audit(row,frames)
                assert row['success'] and row['action']=='jump'
                print(name,report,row['landing'],row['energy']['batteryJ'],flush=True)
                item = dict(report,domain=row['domain'],success=row['success'],frames=frames,
                            landing=row['landing'],energy=row['energy'])
                dest.write(json.dumps(item,allow_nan=False,default=lambda v:v.item())+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--film',type=Path)
    parser.add_argument('--film-only',action='store_true')
    parser.add_argument('--out',type=Path,default=OUT/'paired.json')
    args = parser.parse_args()
    if args.film:
        # Replay the slowest previous landing on the pre-existing P0 dynamics set.
        previous = json.loads((HERE/'results/jump_power/stress.json').read_text())
        idx = max(range(48),key=lambda i:previous['varied']['current'][i]['landing']['settleS'])
        film(args.site,args.film,list(varied())[idx])
    if args.film_only:
        return
    tasks = [(args.site,engine,label,old) for engine,label in (
        ('native','eval'),('wasm','eval'),('native','stress'),('native','varied'),('native','fresh'))
        for old in (True,False)]
    data = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for (_,engine,label,old),result in zip(tasks,pool.map(measure,tasks)):
            data.setdefault(engine+'_'+label,{})['previous' if old else 'current'] = result
    for name,pair in data.items():
        a,b = pair['previous']['rows'],pair['current']['rows']
        assert all(all(x[k]==y[k] for k in ('challenge','pace','domain')) for x,y in zip(a,b))
        if name=='native_eval':
            source = json.loads((HERE/'results/jump_power/paired.json').read_text())['native']['current']
            for x,y in zip(a,source['rows']):
                for k in ('batteryJ','peakW','peak100W','bodyGapM','seconds'):
                    assert math.isclose(x[k],y[k],abs_tol=1e-6),(k,x[k],y[k])
        if name=='wasm_eval':
            for version in ('previous','current'):
                ref = data['native_eval'][version]['rows']
                for x,y in zip(pair[version]['rows'],ref):
                    for k in ('passed','tiltDeg','settleS','bodyGapM','batteryJ','peakW','peak100W','seconds'):
                        assert math.isclose(x[k],y[k],abs_tol=1e-5),(k,x[k],y[k])
        matches = [(x,y) for x,y in zip(a,b) if x['passed'] and y['passed']]
        pair['paired'] = len(matches)
        pair['improved'] = {k:sum(y[k]>x[k] if k.endswith('GapM') else y[k]<x[k] for x,y in matches)
                            for k in ('tiltDeg','settleS','bodyGapM','batteryJ') if matches and k in matches[0][0]}
    args.out.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()
