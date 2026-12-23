"""Compare a frozen D1 controller on historical cases, two local sweeps and fresh terrain."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco as mj
import numpy as np

from . import efficient_reference as ref, hard_audit as hard, robust_audit as robust
from .confidence_audit import HIT, MODES
from .continuous_rollout import evaluate_group, velocity, BASELINE
from .d435_run import digest
from .efficient_audit import key
from .hard_report import summarize
from .mixed_eval import write_csv

ROOT = Path(__file__).parent/'results/hard/audit'
ANCHORS = (('terrain',6758),('combined',6698))
UNSEEN, JITTER, SENSOR = 262206,262216,262226
CHECKS = (*hard.CHECKS,*ANCHORS,('terrain',6698),('combined',6758),('depth',6716),
          ('sensor',6790),('combined',6813),('terrain',6848))
# Pinned to commit 60cbea7. Each table hash covers ref.FILES in order.
AUDIT_SHA = '7e4deebadc4f6f5c072ba7947770790f8916d2ad6a5f5a6c75395e418004df97'
TABLE_SHA = dict(
    common='fb8f102961e083533b3313d993ddbaee8e0d428351b714d5f35132719dab2c3b',
    prior='df77c2b9d2fa6a4ce1058d87dc6df5acb23ff740343cb25e5dfa9479d5580c82',
    history='0094e12d623fd6df5bbdc96fb3d8b5f0e11b306cea2beeaf4ddf6ffcbb64483e',
    local='9656c73d54cdbc8caad43b9f823a3cf012e6a62949a1c299fef1d08f68d2906c',
    fresh='c0fbe0f49cddc81dc8934722dc6eb77e3c4a0f78d3179462e14e1d1389b028e7',
    geometry='3d8f50dc101b46a40943bcd8556d5840e003208c7f0c010f7bdec94aa2514861',
    confirm='93d7aed0930c50469bbe3713f91040303d0316c830b7f81b4f124e80c9a9639f',
    confirm_local='7d53c627d4663f7f62841647bfa6c4e6c38c9f0f8f19279dca1f7674bf42208c',
    confirm_geometry='560d4e270f26f2111c6b44e08206cd904ed89267dc5c0d3d3840ff6bf50ad0e8')


def approach(anchor,i,speed,start):
    # Speed bands are report labels only. The controller receives the real-valued command.
    band = 'low' if speed<.55 else 'mid' if speed<.75 else 'fast'
    m = robust._case(anchor['suite'],i,band,speed,anchor['seed'],start,anchor['noise_seed'],
                     center=anchor['case'],scenario=anchor['scenario'])
    return dict(m,sensor_seed=anchor['sensor_seed'])


def nearby(anchors):
    rng = np.random.default_rng(JITTER)

    def offsets(width):
        # One sample per stratum. The first half also covers all 16 coarse strata
        # so we can repeat it with new sensor draws while holding everything else fixed.
        even = np.arange(0,32,2)
        side = rng.integers(0,2,16)
        bins = np.r_[rng.permutation(even+side),rng.permutation(even+1-side)]
        return width*(2*(bins+rng.random(32))/32-1)

    for j,a in enumerate(anchors):
        speeds,starts = a['speed']+offsets(.006),a['start']+offsets(.015)
        for i,(v,x) in enumerate(zip(speeds,starts,strict=True),6884+32*j):
            yield approach(a,i,v,x)


def groups():
    sets = hard.groups()
    lookup = {key(m):m for group in sets.values() for m in group}
    anchors = [lookup[k] for k in ANCHORS]
    sets['unseen'] = list(hard.fresh(UNSEEN,6860))
    sets['nearby'] = list(nearby(anchors))
    sets['resampled'] = [dict(m,case=6948+j,source_case=m['case'],sensor_seed=SENSOR*1000+j)
                         for j,m in enumerate(sets['nearby'][32:48])]
    sets['sweep'] = [approach(a,6964+j,v/100,a['start']) for a in anchors
                     for j,v in enumerate(range(45,81))]
    return sets


def archives(sets,baseline):
    """The old after arm becomes the new before arm only on a complete match."""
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
            payload = {f:(ROOT/kind/f).read_bytes() for f in ref.FILES}
            if ref._hash_group(hashlib.sha256(b).hexdigest() for b in payload.values())!=expected:
                raise ValueError(f'Archive checksum mismatch in {kind}')
            if json.loads(payload['summary.json'])['after_sha256']!=report['after_sha256']:
                raise ValueError(f'Different policy in {kind}')
            cache.update(ref._load_table(payload,{key(m):m for m in sets[kind]}))
        if len(cache)!=1116 or not set(CHECKS)<=cache.keys():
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


def curve(specs,results):
    """Keep failures on the speed curve. Missing measurements remain empty in CSV."""
    fields = ('active_pass',HIT,'active_traverse_within_5pct','uncrossed_step','stalled',
              'traverse_mps','abs_bias_pct','speed_std_mps','max_pitch_deg',
              'rear2_edge_mm','rear3_edge_mm','rear23_free','rear23_upward_impulse_ns')
    for m in specs:
        pair,_ = results[key(m)]
        point = m.copy()
        for mode,(row,steps,_) in zip(MODES,pair,strict=True):
            point.update({mode+'_'+k:row[k] for k in fields})
            for step in steps[1:3]:
                for axle in ('front','rear'):
                    for metric in ('lead_ms','flex_rad'):
                        point[f"{mode}_{axle}{step['step']}_{metric}"] = step[axle+'_'+metric]
        yield point


def scores(root,sets):
    """Use the previous release's metric definitions, checking each written comparison."""
    batches = {}
    for kind,specs in sets.items():
        with (root/kind/'episodes.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        pairs = batches[kind] = list(zip(rows[::2],rows[1::2],strict=True))
        for m,pair in zip(specs,pairs,strict=True):
            for mode,r in zip(MODES,pair,strict=True):
                if ((r['suite'],int(r['case']))!=key(m) or r['mode']!=mode or
                    any(float(r[k])!=m[k] for k in ('speed','seed','start','noise_seed','sensor_seed'))):
                    raise ValueError(f'Approach mismatch in {kind}: {key(m)}')
    regression = batches['regression'] = [p for name in TABLE_SHA for p in batches[name]]
    standard = batches['standard'] = [p for p in regression+batches['unseen'] if p[0]['suite']=='clean']
    batches['fast_standard'] = [p for p in standard if p[0]['split']=='fast']
    batches['fast_sweep'] = [p for p in batches['sweep'] if p[0]['split']=='fast']
    batches['resampled_reference'] = batches['nearby'][32:48]
    for suite,case in ANCHORS:
        batches[f'anchor_{case}'] = [p for p in regression
                                     if (p[0]['suite'],int(p[0]['case']))==(suite,case)]
        for name in ('nearby','sweep'):
            batches[f'{name}_{case}'] = [p for p in batches[name] if int(p[0]['center'])==case]
    report = {}
    for name,rows in batches.items():
        result = report[name] = summarize(rows)
        for j,mode in enumerate(MODES):
            result[mode]['second_not_crossed'] = sum(p[j]['uncrossed_step']=='2' for p in rows)
            result[mode]['rear23_positive_edge'] = sum(int(p[j]['rear23_positive_edge']) for p in rows)
    (root/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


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
        specs.sort(key=lambda m:(key(m) in cache,m['speed']))
        tasks = [(m,('after',),variants[1:]) if key(m) in cache else (m,MODES,variants)
                 for m in specs]
        results = {}
        for i,(m,(rows,ticks)) in enumerate(zip(specs,pool.map(evaluate_group,tasks),strict=True),1):
            k = key(m)
            results[k] = ((cache[k],*rows) if k in cache else rows,ticks)
            if i%100==0:
                print(i,'/',len(specs),'pairs',flush=True)
    if digest(BASELINE)!=hashes['before_sha256'] or digest(weights)!=hashes['after_sha256']:
        raise RuntimeError('Policy changed during evaluation')
    shared = 0
    for kind,group in sets.items():
        # The historical local writer groups by scenario without assuming all speed bands.
        layout = 'local' if kind in ('nearby','resampled','sweep') else kind
        shared += hard.save(root/kind,layout,group,results,hashes)
    write_csv(root/'sweep/curve.csv',list(curve(sets['sweep'],results)))
    scores(root,sets)
    report = dict(**hashes,jobs=jobs,archive=info,trials=len(specs),
                  counts={k:len(g) for k,g in sets.items()},shared_ticks=shared,
                  reused=len(cache)-info['checks'] if cache else 0,
                  simulations=2*len(specs)-len(cache)+info['checks'],
                  anchors=ANCHORS,unseen_seed=UNSEEN,jitter_seed=JITTER,sensor_seed_base=SENSOR*1000,
                  speed_jitter_mps=.006,start_jitter_m=.015,sweep_mps=[v/100 for v in range(45,81)],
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
