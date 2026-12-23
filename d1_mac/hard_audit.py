"""Frozen paired regressions, a #6570 neighbourhood and unseen stratified tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco as mj
import numpy as np

from . import confidence_audit as audit, confidence_holdout as holdout
from . import efficient_audit, efficient_reference as ref, robust_audit as robust
from .d435_run import digest
from .efficient_audit import key
from .hard_rollout import evaluate_group, velocity, BASELINE
from .mixed_eval import write_csv

ROOT = Path(__file__).parent/'results/efficient'
ANCHOR, LOCAL_SEED, LOCAL_FIRST, LOCAL_N = 6570, 262016, 6676, 40
SEED, FIRST = 262026, 6716
GEOMETRY_SEED, GEOMETRY_FIRST, GEOMETRY_N = 262036, 6740, 32
POOL = range(262036000,262056000)
CONFIRM_SEED, CONFIRM_FIRST = 262120, 6772
FINAL_POOL = range(262135000,262155000)
NEARBY = ('local','geometry','confirm_local','confirm_geometry')
CHECKS = (*ref.CHECKS, ('clean',6652), ('terrain',6659), ('combined',6665), ('sensor',6673))
# The "fresh" split in 5b2a327 is now a regression split called "prior".
AUDIT_SHA = 'fbe154ed0d6ddc563ef68d0cd928aa573e584b7ef2e860cf65fedcab4644c13b'
TABLE_SHA = dict(common='c367223e8aa391185a20e4bf1cbbb5dac56a407032a4d62a830d63816d450980',
                 prior='00974e91a5730151d68c3ac7f4086c536ae1ff758d348cd6e6dafb7b8cac115e',
                 history='32dd94c8a4c33d87c4a46d05c0f3f760d5eaa1ce820aead1ed987861c3af59ea')


@lru_cache(maxsize=2)
def nearest(anchor_seed,pool=POOL):
    """Rank geometry only, before either policy runs. Ties go to the lower seed."""
    def dimensions(seed):
        heights,gaps = robust.geometry('terrain',seed)
        return *heights,*gaps

    # Normalize each difference by its uniform randomization half-range in metres.
    candidates = np.array([dimensions(seed) for seed in pool])
    scaled = (candidates-dimensions(anchor_seed))/([.004]*4+[.015]*3)
    distances = np.linalg.norm(scaled,axis=1)
    return tuple((pool[i],float(distances[i]))
                 for i in np.argsort(distances,kind='stable')[:GEOMETRY_N])


def nearby(seed,first,n,vary_geometry,pool=POOL):
    anchor = next(m for m in holdout.cases('combined') if m['case']==ANCHOR)
    rng = np.random.default_rng(seed)

    def jitter(width):
        return width*(2*(rng.permutation(n)+rng.random(n))/n-1)

    speeds = anchor['speed']+jitter(.008)
    starts = anchor['start']+jitter(.020)
    layouts = nearest(anchor['noise_seed'],pool) if vary_geometry else [(anchor['noise_seed'],None)]*n
    for suite in ('terrain','combined'):
        for j,(speed,start,(noise,distance)) in enumerate(zip(speeds,starts,layouts,strict=True)):
            m = robust._case(suite,first+j,anchor['split'],speed,anchor['seed'],start,
                             noise,center=ANCHOR,scenario=suite)
            if vary_geometry:
                m['geometry_l2'] = distance
            # Geometry and sensing use independent generators even with the same seed.
            yield dict(m,sensor_seed=noise if vary_geometry else seed*1000+j)


def local():
    yield from nearby(LOCAL_SEED,LOCAL_FIRST,LOCAL_N,False)


def geometry():
    yield from nearby(GEOMETRY_SEED,GEOMETRY_FIRST,GEOMETRY_N,True)


def fresh(seed=SEED,first=FIRST):
    for name in holdout.SCENARIOS:
        specs = robust._independent(seed,first)
        subset = (s for j,s in enumerate(specs) if j%8 in (1,6))
        for i,(_, *args) in enumerate(subset,first):
            meta = robust._case(name,i,*args,scenario=name)
            yield dict(meta,sensor_seed=meta['noise_seed'])


def groups():
    return dict(common=list(holdout.cases()),prior=list(efficient_audit.fresh()),
                history=[audit.get_case(*k) for k in ref.HISTORY],
                local=list(local()),fresh=list(fresh()),geometry=list(geometry()),
                confirm=list(fresh(CONFIRM_SEED,CONFIRM_FIRST)),
                confirm_local=list(nearby(262125,6796,32,False)),
                confirm_geometry=list(nearby(262135,6828,32,True,FINAL_POOL)))


def archives(sets,baseline):
    """Read only pinned reference bytes, including the old policy and numerical stack."""
    info = dict(mujoco=mj.__version__,numpy=np.__version__,python=platform.python_version(),
                platform=platform.system(),machine=platform.machine())
    try:
        raw = (ROOT/'audit.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=AUDIT_SHA:
            raise ValueError('Audit checksum mismatch')
        report = json.loads(raw)
        info.update(input_sha256=ref._input_digest())
        if any(report['archive'][k]!=v for k,v in info.items()):
            raise ValueError('Different ATEC inputs, actors or runtime')
        if report['after_sha256']!=digest(baseline):
            raise ValueError('Different baseline weights')
        cache = {}
        for kind,expected in TABLE_SHA.items():
            folder = ROOT/('fresh' if kind=='prior' else kind)
            payload = {f:(folder/f).read_bytes() for f in ref.FILES}
            if ref._hash_group(hashlib.sha256(b).hexdigest() for b in payload.values())!=expected:
                raise ValueError(f'Archive checksum mismatch in {kind}')
            if json.loads(payload['summary.json'])['after_sha256']!=report['after_sha256']:
                raise ValueError(f'Different policy in {kind}')
            cache.update(ref._load_table(payload,{key(m):m for m in sets[kind]}))
        if len(cache)!=604 or not set(CHECKS)<=cache.keys():
            raise ValueError('Incomplete reference set')
    except (OSError,ValueError,KeyError,csv.Error) as exc:
        return {},dict(info,compatible=False,reason=str(exc))
    return cache,dict(info,compatible=True,sha256=TABLE_SHA,audit_sha256=AUDIT_SHA)


def verify(pool,sets,baseline,base,rerun):
    if rerun:
        return {},dict(compatible=False,reason='Requested full recomputation',checks=0)
    cache,info = archives(sets,baseline)
    info.update(checks=0)
    if cache:
        specs = {key(m):m for group in sets.values() for m in group}
        tasks = [(specs[k],('before',),[base]) for k in CHECKS]
        results = list(pool.map(evaluate_group,tasks))
        info.update(checks=len(results),rechecked=CHECKS)
        for k,((live,),_) in zip(CHECKS,results,strict=True):
            if cache[k]!=live:
                return {},dict(info,compatible=False,reason=f'Live mismatch {k}')
            cache[k] = live
    return cache,info


def scores(kind,pairs):
    if kind=='history':
        return dict(history=audit.summarize(pairs))
    result = {}
    for name in (('terrain','combined') if kind in NEARBY else holdout.SCENARIOS):
        group = [p for p in pairs if p['suite']==name]
        stats = result[name] = audit.summarize(group)
        if kind not in NEARBY:
            stats['bands'] = {b:audit.summarize([p for p in group if p['split']==b])
                              for b,*_ in audit.BANDS}
    return result


def save(out,kind,specs,results,hashes):
    pairs,episodes,risers,progress = [],[],[],[]
    shared = 0
    for m in specs:
        (before,after),ticks = results[key(m)]
        shared += ticks
        pairs.append(robust.pair(m,before[0],after[0]))
        for row,steps,motion in (before,after):
            if any(row[k]!=v for k,v in m.items()):
                raise ValueError(f'Wrong approach {key(m)}')
            episodes.append(row)
            risers.extend(steps)
            progress.append(motion)
    for name,rows in [('episodes',episodes),('risers',risers),('progress',progress)]:
        write_csv(out/(name+'.csv'),rows)
    with (out/'failures.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(episodes[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r[audit.HIT])
    summary = dict(**hashes,trials=len(pairs),shared_ticks=shared,**scores(kind,pairs))
    (out/'summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n')
    return shared


def evaluate(root,weights,jobs=8,rerun=False):
    start = perf_counter()
    root,weights = Path(root),Path(weights)
    hashes = dict(before_sha256=digest(BASELINE),after_sha256=digest(weights))
    variants = [velocity(BASELINE),velocity(weights)]
    sets = groups()
    specs = [m for group in sets.values() for m in group]
    if len(set(map(key,specs)))!=len(specs):
        raise ValueError('Duplicate evaluation case')
    for kind in sets:
        (root/kind).mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cache,info = verify(pool,sets,BASELINE,variants[0],rerun)
        print('verified',len(cache),'checks',info['checks'],info.get('reason',''),flush=True)
        # Schedule long paired jobs first, then fill the pool with single-policy runs.
        specs.sort(key=lambda m:(key(m) in cache,m['speed']))
        tasks = [(m,('after',),variants[1:]) if key(m) in cache else (m,audit.MODES,variants)
                 for m in specs]
        results = {}
        for i,(m,(rows,ticks)) in enumerate(zip(specs,pool.map(evaluate_group,tasks),strict=True),1):
            k = key(m)
            results[k] = ((cache[k],*rows) if k in cache else rows,ticks)
            if i%100==0:
                print(i,'/',len(specs),'pairs',flush=True)
    if digest(BASELINE)!=hashes['before_sha256'] or digest(weights)!=hashes['after_sha256']:
        raise RuntimeError('Policy changed during evaluation')
    shared = sum(save(root/k,k,group,results,hashes) for k,group in sets.items())
    report = dict(**hashes,jobs=jobs,archive=info,trials=len(specs),
                  counts={k:len(g) for k,g in sets.items()},shared_ticks=shared,
                  reused=len(cache)-info['checks'] if cache else 0,
                  simulations=2*len(specs)-len(cache)+info['checks'],
                  common_seed=holdout.SEED,prior_seed=efficient_audit.SEED,
                  local_seed=LOCAL_SEED,anchor=ANCHOR,fresh_seed=SEED,
                  confirm_seed=CONFIRM_SEED,confirm_local_seed=262125,confirm_geometry_seed=262135,
                  confirm_pool_inclusive=[FINAL_POOL[0],FINAL_POOL[-1]],
                  geometry_seed=GEOMETRY_SEED,geometry_pool_inclusive=[POOL[0],POOL[-1]],
                  geometry_scale_mm=[4]*4+[15]*3,speed_jitter_mps=.008,start_jitter_m=.020,
                  mujoco=mj.__version__,numpy=np.__version__,elapsed_s=perf_counter()-start)
    (root/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['trials'],'pairs',report['elapsed_s'],'seconds',flush=True)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--weights',required=True,type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--rerun-baseline',action='store_true')
    args = parser.parse_args()
    evaluate(args.root,args.weights,args.jobs,args.rerun_baseline)
