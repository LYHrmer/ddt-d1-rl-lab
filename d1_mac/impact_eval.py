"""Matched full-navigation trials against 3b2dbe0. Emit the six touchdown replays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import mean

from .jump_impact import ROOT
from .jump_impact_train import HARD
from .power_stress import varied
from .recovery_eval import HERE,run,audit,summary

SEEDS = dict(varied=502187,fresh=830479,holdout=841097)
SUITES = {'native_eval':24,'wasm_eval':24,'native_stress':15,**{'native_'+s:48 for s in SEEDS}}
KEYS = ('tiltDeg','impactG','settleS','bodyGapM','batteryJ','peakW','peak100W','seconds')
VERSIONS = ('previous','current')


def selected(rows):
    stats = summary(rows)
    values = [r['impactG'] for r in rows if r['passed']]
    if values:
        stats['impactG'] = dict(mean=mean(values),worst=max(values))
    return dict(summary=stats,rows=rows)


def replay(site,folder,version):
    folder.mkdir(exist_ok=True,parents=True)
    cases = list(varied(SEEDS['fresh']))
    old = version=='previous'
    name = 'jump_old.json' if old else 'jump_new.json'
    runs = run(site,'varied',False,rows=[cases[i] for i in HARD],
               baseline='recovery' if old else None)
    with (folder/name).open('w') as dest:
        for i,row in zip(HARD,runs,strict=True):
            frames = []
            report = audit(row,frames)
            assert row['success'] and row['action']=='jump'
            assert math.isclose(frames[-1]['landing']['impactG'],row['landing']['impactG'])
            assert abs(report['bodyGapM']-row['landing']['bodyGapM'])<1e-6
            item = dict(report,index='样本 #'+str(i),domain=row['domain'],success=row['success'],
                        frames=frames,landing=row['landing'],energy=row['energy'])
            dest.write(json.dumps(item,allow_nan=False,default=lambda v:v.item())+'\n')
            print(version,i,row['landing'],row['energy']['batteryJ'],flush=True)


def measure(task):
    site,cache,name,version = task
    engine,label = name.split('_')
    batch = list(varied(SEEDS[label])) if label in SEEDS else None
    runs = run(site,'varied' if batch else label,False,engine,batch,
               'recovery' if version=='previous' else None)
    assert len(runs)==SUITES[name]
    rows = []
    for row in runs:
        passed = (row['success'] and row['action']=='jump' and row['air'] and
                  not row['wheelContact'] and row['landing']['count']==1)
        rows.append(dict(passed=passed,**{k:row[k] for k in ('challenge','pace','state','action','seconds')},
                         domain=row.get('domain',{}),**row['landing'],
                         **{k:row['energy'][k] for k in ('batteryJ','peakW','peak100W','overloadJ')}))
    stats = selected(rows)
    print(name,version,stats['summary'],flush=True)
    (cache/f'{name}_{version}.json').write_text(json.dumps(stats,allow_nan=False))


def collect(cache,out):
    reference = json.loads((HERE/'results/jump_recovery/paired.json').read_text())
    data = {name:{v:json.loads((cache/f'{name}_{v}.json').read_text()) for v in VERSIONS}
            for name in SUITES}
    data['native_hard'] = {v:selected([data['native_fresh'][v]['rows'][k] for k in HARD])
                           for v in VERSIONS}
    for name,pair in data.items():
        a,b = [pair[v]['rows'] for v in VERSIONS]
        assert len(a)==len(b)==SUITES.get(name,6)
        assert all(all(x[k]==y[k] for k in ('challenge','pace','domain')) for x,y in zip(a,b))
        if name in reference:
            for x,y in zip(a,reference[name]['current']['rows'],strict=True):
                assert x['passed']==y['passed']
                for k in KEYS:
                    if k in y:
                        assert math.isclose(x[k],y[k],abs_tol=1e-6),(name,k,x[k],y[k])
        if name=='wasm_eval':
            for v in VERSIONS:
                for x,y in zip(pair[v]['rows'],data['native_eval'][v]['rows'],strict=True):
                    for k in ('passed',*KEYS):
                        assert math.isclose(x[k],y[k],abs_tol=1e-5),(name,k,x[k],y[k])
        matches = [(x,y) for x,y in zip(a,b) if x['passed'] and y['passed']]
        pair['paired'] = len(matches)
        pair['improved'] = {k:sum(y[k]>x[k] if k.endswith('GapM') else y[k]<x[k]
                                  for x,y in matches) for k in KEYS}
    out.write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--film',type=Path)
    p.add_argument('--film-only',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'paired.json')
    p.add_argument('--version',choices=VERSIONS)
    p.add_argument('--collect-only',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a = p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    versions = [a.version] if a.version else VERSIONS
    with ThreadPoolExecutor(a.workers) as pool:
        if a.film:
            list(pool.map(lambda v:replay(a.site,a.film,v),versions))
        if a.film_only:
            return
        if not a.collect_only:
            tasks = [(a.site,a.cache,n,v) for n in SUITES for v in versions]
            list(pool.map(measure,tasks))
    if not a.version:
        collect(a.cache,a.out)


if __name__=='__main__':
    main()
