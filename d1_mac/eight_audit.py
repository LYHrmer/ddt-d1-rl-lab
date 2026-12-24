"""Run full matched trials against the actual previous Mac checkpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from . import curriculum_audit as audit
from .d435_run import digest
from .eight_policy import BASELINE
from .eight_train import sample

REFERENCE = '9be00c78924a558df55482d82e2c400877f9905f88117fb4e2241351e9805db3'
SEED = 266903


def holdout(seed,sensor):
    rng = np.random.default_rng(seed)
    for j,(band,lo,hi) in enumerate(audit.terrain.BANDS):
        for k in range(24):
            v = lo+(hi-lo)*(k+rng.random())/24
            m = sample(rng,v,noise=sensor,variable=bool(k%2))
            yield dict(case=1+24*j+k,split=band,treads='variable' if k%2 else 'fixed',**m)


def suites(seed=SEED):
    return {'terrain': (audit.terrain.SEED,audit.terrain.cases),
            'clean': (seed,partial(holdout,seed,False)),
            'sensor': (seed+1,partial(holdout,seed+1,True)),
            'standard': (None,audit.standard),
            'fresh': (seed+2,partial(audit.fresh,seed+2)),
            'stress': (audit.stress.SEED,audit.stress.cases)}


def compare(pairs):
    # Never compare a truncated contact trace with a complete traversal.
    shared = [(e,s) for e,s in pairs if all(r['wheels_crossed'] for r in e)]
    stable = [(e,s) for e,s in pairs if all(r['park_pass'] for r in e)]
    report = dict(trials=len(pairs),paired_crossed=len(shared),paired_parked=len(stable))
    for j,mode in enumerate(audit.MODES):
        rows = [e[j] for e,s in pairs]
        result = report[mode] = {k:int(sum(r[k] for r in rows)) for k in
                                 ('park_pass','active_pass','hit','term','within')}
        for key,subset in [('crossed',shared),('parked',stable)]:
            if not subset:
                continue
            total = [sum(r[axle+'_upward_impulse_ns'] for r in s if r['mode']==mode
                         for axle in ('front','rear')) for _,s in subset]
            result[key+'_impulse_ns'] = float(np.mean(total))
            for axle in ('front','rear'):
                impulses = [sum(r[axle+'_upward_impulse_ns'] for r in s if r['mode']==mode)
                            for _,s in subset]
                result[key+'_'+axle+'_ns'] = float(np.mean(impulses))
            errors = [abs(e[j]['traverse_ratio']-1.) for e,_ in subset if e[j]['traverse_ratio'] is not None]
            result[key+'_speed_n'] = len(errors)
            result[key+'_abs_bias_pct'] = float(100*np.mean(errors)) if errors else None
    return report


def breakdown(held):
    comparisons = {}
    if held:
        comparisons['all'] = compare(held)
        for field in ('split','treads'):
            for key in sorted({e[0][field] for e,s in held}):
                comparisons[key] = compare([(e,s) for e,s in held if e[0][field]==key])
        for band in ('low','mid','fast'):
            for tread in ('fixed','variable'):
                rows = [(e,s) for e,s in held if e[0]['treads']==tread and e[0]['split']==band]
                if rows:
                    comparisons[band+'_'+tread] = compare(rows)
    return comparisons


def evaluate(out,weights,jobs=8,groups=None,seed=SEED):
    if not 1<=jobs<=8:
        raise ValueError('Use 1 to 8 workers')
    if digest(BASELINE)!=REFERENCE:
        raise ValueError('Previous D1-Terrain weights have changed')
    test = partial(audit.pair,baseline=BASELINE)
    common = dict(before_sha256=REFERENCE,after_sha256=digest(weights),jobs=jobs,
                  numpy=np.__version__,mujoco=mj.__version__)
    out.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    counts,held = {},[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name,(suite_seed,design) in suites(seed).items():
            if groups and name not in groups:
                continue
            specs = sorted(design(),key=lambda s:s['case'])
            counts[name] = len(specs)
            if len({s['case'] for s in specs})!=len(specs):
                raise ValueError('Duplicate case')
            tasks = sorted(specs,key=lambda s:-s.get('drive_m',5.)/s['speed'])
            t = perf_counter()
            results = {}
            for spec,result in zip(tasks,pool.map(test,((weights,m) for m in tasks)),strict=True):
                results[spec['case']] = result
                if len(results)%40==0:
                    print(name,len(results),'/',len(tasks),round(perf_counter()-t,1),flush=True)
            if digest(weights)!=common['after_sha256'] or digest(BASELINE)!=REFERENCE:
                raise ValueError('Checkpoint changed')
            audit.save(out/name,name,specs,results,dict(**common,seed=suite_seed,trials=len(specs),
                       episodes=2*len(specs),elapsed_s=perf_counter()-t))
            if name in ('clean','sensor'):
                held.extend(results.values())
    comparisons = breakdown(held)
    report = dict(**common,counts=counts,holdout=comparisons,trials=sum(counts.values()),simulations=2*sum(counts.values()),
                  elapsed_s=perf_counter()-start)
    if not groups:
        (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--groups',nargs='+',choices=suites())
    args = p.parse_args()
    evaluate(args.out,args.weights,args.jobs,args.groups,args.seed)
