"""Evaluate a frozen speed update against a verified release and fresh paired cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

from . import confidence_audit as audit, confidence_holdout as prior
from . import efficient_reference as ref, robust_audit as robust
from .d435_run import digest
from .efficient_rollout import evaluate_group, velocity
from .mixed_eval import write_csv

SEED, FIRST = 261906, 6652


def fresh():
    for name in prior.SCENARIOS:
        specs = robust._independent(SEED, FIRST)
        subset = (s for j,s in enumerate(specs) if j%8 in (1,6))
        for i,(_, *args) in enumerate(subset,FIRST):
            meta = robust._case(name,i,*args,scenario=name)
            yield dict(meta,sensor_seed=meta['noise_seed'])


def key(m):
    return m['suite'],m['case']


def run(pool,specs,modes,weights):
    order = sorted(range(len(specs)),key=lambda i:specs[i]['speed'])
    tasks = [(specs[i],modes,weights) for i in order]
    output = [None]*len(order)
    ticks = 0
    for j,(i,(rows,prefix)) in enumerate(zip(order,pool.map(evaluate_group,tasks),strict=True),1):
        output[i] = rows
        ticks += prefix
        if j%120==0:
            print(j,'/',len(order),'approaches',flush=True)
    return output,ticks


def verify(pool,specs,base,rerun):
    if rerun:
        return {},dict(compatible=False,reason='Requested full recomputation',checks=0)
    cache,info = ref.archives()
    info['checks'] = 0
    if not cache:
        return cache,info
    checks = [m for m in specs if key(m) in ref.CHECKS]
    if set(map(key,checks))!=set(ref.CHECKS) or set(cache)!=set(map(key,specs)):
        return {},dict(info,compatible=False,reason='Incomplete case set')
    results,_ = run(pool,checks,('before',),[base])
    info['checks'] = len(checks)
    for m,(live,) in zip(checks,results,strict=True):
        if live!=cache[key(m)]:
            return {},dict(info,compatible=False,reason=f'Live mismatch {key(m)}')
        cache[key(m)] = live
    return cache,info


def evaluate_set(pool,out,specs,weights,cache,hashes,kind):
    out.mkdir(parents=True,exist_ok=False)
    if cache:
        rows,ticks = run(pool,specs,('after',),weights[1:])
        rows = [(cache[key(m)],a) for m,(a,) in zip(specs,rows,strict=True)]
    else:
        rows,ticks = run(pool,specs,('before','after'),weights)
    pairs,episodes,risers,progress = [],[],[],[]
    for meta,(before,after) in zip(specs,rows,strict=True):
        pairs.append(robust.pair(meta,before[0],after[0]))
        for row,steps,motion in (before,after):
            episodes.append(row)
            risers.extend(steps)
            progress.append(motion)
    if kind=='common':
        scores = prior.grouped(pairs)
    elif kind=='fresh':
        scores = {}
        for name in prior.SCENARIOS:
            group = [p for p in pairs if p['suite']==name]
            if [p['case'] for p in group]!=list(range(FIRST,FIRST+24)):
                raise ValueError('Incomplete fresh comparisons')
            stats = scores[name] = audit.summarize(group)
            stats['bands'] = {b:audit.summarize([p for p in group if p['split']==b])
                              for b,*_ in audit.BANDS}
    else:
        scores = dict(history=audit.summarize(pairs))
    for name,rows in [('pairs',pairs),('episodes',episodes),('risers',risers),('progress',progress)]:
        write_csv(out/(name+'.csv'),rows)
    with (out/'failures.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(episodes[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r[audit.HIT])
    report = dict(**hashes,trials=len(pairs),shared_ticks=ticks,**scores)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return len(pairs)*(1 if cache else 2)


def evaluate(root,jobs=8,rerun=False):
    start = perf_counter()
    path = root/'fit/final.npz'
    hashes = dict(before_sha256=digest(ref.BASELINE),after_sha256=digest(path))
    fit = json.loads((root/'fit/fit.json').read_text())
    if (hashes['before_sha256'],hashes['after_sha256'])!=(fit['initial_sha256'],fit['sha256']):
        raise ValueError('Policy changed since training')
    weights = [velocity(ref.BASELINE),velocity(path)]
    specs = list(ref.cases())
    common,history = specs[:-len(ref.HISTORY)],specs[-len(ref.HISTORY):]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cache,info = verify(pool,specs,weights[0],rerun)
        print('verified reference',len(cache),'live checks',info['checks'],info.get('reason',''),flush=True)
        n = evaluate_set(pool,root/'common',common,weights,cache,hashes,'common')
    main_s = perf_counter()-start
    print('common',main_s,flush=True)
    extra = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        nh = evaluate_set(pool,root/'history',history,weights,cache,hashes,'history')
        nf = evaluate_set(pool,root/'fresh',list(fresh()),weights,{},hashes,'fresh')
    if digest(ref.BASELINE)!=hashes['before_sha256'] or digest(path)!=hashes['after_sha256']:
        raise RuntimeError('Policy changed during evaluation')
    report = dict(**hashes,jobs=jobs,archive=info,common_s=main_s,common_n=n+info['checks'],
                  reused=sum(key(m) not in ref.CHECKS for m in common) if cache else 0,
                  fresh_seed=SEED,common_seed=prior.SEED,fresh_n=nf,history_n=nh,
                  extra_s=perf_counter()-extra)
    (root/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('additional tests',report['extra_s'],flush=True)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--rerun-baseline',action='store_true')
    args = p.parse_args()
    evaluate(args.root,args.jobs,args.rerun_baseline)
