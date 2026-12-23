"""Rank controllers on active completion before comparing motion quality."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode
from .smooth_policy import BASELINE,save
from .smooth_train import BANDS, SupportAudit, metrics

SEED = 251203


def development(extra=False):
    """Use a different distance permutation for each band and each P1 actor."""
    rng = np.random.default_rng(SEED+int(extra))
    n = 12 if extra else 6
    for b,(lo,hi) in BANDS.items():
        for seed in (41,42,43):
            x_bins = rng.permutation(n)
            for i in range(n):
                f = (i+rng.random())/n
                if not extra and i in (0,n-1):
                    f = float(i>0)
                if extra and i<3:
                    f *= .5
                if extra and i>=n-3:
                    f = 1.-(1.-f)*.5
                v = min(hi if b=='fast' else float(np.nextafter(hi,lo)),lo+f*(hi-lo))
                x = .35-.70*(int(x_bins[i])+rng.random())/n
                yield b,seed,v,x


def failures(out):
    with (out/'train/sampled.csv').open(newline='') as f:
        return list(dict.fromkeys((r['band'],int(r['seed']),float(r['speed']),float(r['x']))
                                  for r in csv.DictReader(f) if r['hit']=='0'))


def evaluate(task):
    path,(band,seed,v,x),stage = task
    row,steps,_ = run_episode(path,seed,v,x,audit_type=SupportAudit)
    return dict(name=path.stem,stage=stage,band=band,seed=seed,speed=v,x=x,**metrics(row,steps))


def summarize(rows):
    """Retry records affect eligibility only. Use balanced development for costs."""
    gate = []
    bands = {b:[r for r in rows if r['band']==b] for b in BANDS}
    for condition in (lambda r:r['active'],lambda r:r['park'],lambda r:r['hit'],
                      lambda r:r['air']>=32 and r['support']>=40):
        misses = [sum(not condition(r) for r in g) for g in bands.values()]
        gate.extend((max(misses),sum(misses)))
    data = {}
    for b,group in bands.items():
        dev = [r for r in group if r['stage']!='retry' and r['active']]
        s = dict(n=len(group),active=sum(r['active'] for r in group),hit=sum(r['hit'] for r in group),
                 min_air=min(r['air'] for r in group),min_support=min(r['support'] for r in group))
        for k in ('std','pitch','rmse','span','bias','up','edge','up2','edge2','up3','edge3'):
            s[k] = float(np.mean([r[k] for r in dev])) if dev else None
        s['abs_bias'] = float(np.mean([abs(r['bias']) for r in dev])) if dev else None
        data[b] = s
    terms = {}
    if all(s['abs_bias'] is not None for s in data.values()):
        lo,fast = data['low'],data['fast']
        terms = dict(low_pitch=lo['pitch']/15.,low_std=lo['std']/.13,low_span=.4*lo['span']/.7,
                     fast_support=(fast['up2']+fast['up3'])/18.,
                     fast_clearance=sum(max(0.,8.-fast[k]) for k in ('edge2','edge3'))/22.,
                     all_speed=sum(s['abs_bias'] for s in data.values())/42.,
                     all_std=sum(s['std'] for s in data.values())/.9,
                     all_support=sum(s['up'] for s in data.values())/350.,
                     worst_edge=sum(max(0.,-s['edge']) for s in data.values())/85.)
    return dict(gate=gate,bands=data,terms=terms,cost=sum(terms.values()) if terms else 1.e6)


def ranked(scores):
    return sorted(scores,key=lambda k:(scores[k]['gate'],scores[k]['cost'],k))


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return f['smooth']


def select(out,jobs):
    folder = out/'train'
    cfg = json.loads((folder/'training.json').read_text())
    checkpoints = sorted(folder.glob('policy-*.npz'))
    if (cfg['baseline_sha256']!=digest(BASELINE) or not checkpoints
            or checkpoints[-1].stem!=f"policy-{cfg['updates']:03}"):
        raise ValueError('Training unfinished or baseline changed')
    paths = {x.stem:x for x in [folder/'initial.npz',*checkpoints]}
    candidates = out/'candidates'
    candidates.mkdir(exist_ok=True)
    report = dict(dev_seed=SEED,stress_seed=SEED+1,baseline_sha256=digest(BASELINE))
    rows = {k:[] for k in paths}
    tasks = [('screen',s) for s in development()]
    hard = failures(out)
    extra = [('challenge',s) for s in development(True)]+[('retry',s) for s in hard]
    def test(pool,names,suite):
        scores = {}
        for name in names:
            records = list(pool.map(evaluate,[(paths[name],s,stage) for stage,s in suite]))
            rows[name].extend(records)
            ss = scores[name] = summarize(rows[name])
            print(suite[0][0],name,ss['gate'],round(ss['cost'],4),*[
                  round(ss['bands'][b][k] or 0.,4) for b,k in [('low','pitch'),('low','std'),
                  ('fast','up2'),('fast','up3'),('fast','edge2'),('fast','edge3')]],flush=True)
        return scores
    def add(name,w):
        paths[name] = candidates/f'{name}.npz'
        save(paths[name],w)
        rows[name] = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        scores = test(pool,list(paths),tasks)
        order = ranked({k:scores[k] for k in scores if k!='initial'})
        # Check that the same improvements survive smaller actions and a two-checkpoint mean.
        a = read(paths[order[0]])
        b = read(paths[order[min(1,len(order)-1)]])
        report['parents'] = order[:2]
        add('mean',.5*(a+b))
        add('scale85',.85*a)
        add('scale65',.65*a)
        for pct in (75,55):
            w = a.copy()
            w[1] *= pct/100.
            add(f'fast{pct}',w)
        scores.update(test(pool,['mean','scale85','scale65','fast75','fast55'],tasks))
        # Initial probe is diagnostic only. Always select a trained controller.
        order = ranked({k:scores[k] for k in scores if k!='initial'})
        report['screen'] = dict(scores=scores,ranked=order,cases=len(tasks))
        top = order[:4]
        stats = test(pool,top,extra)
        if not any(not s['gate'][1] and not s['gate'][5] for s in stats.values()):
            # Keep the trained low-speed endpoint and temper the fast endpoint when
            # an aggressive return misses the next support phase.
            report['fallback_parent'] = ranked(stats)[0]
            parent = read(paths[report['fallback_parent']])
            for pct in (80,60,40):
                w = parent.copy()
                w[1] *= pct/100.
                name = f'fast{pct}'
                add(name,w)
                stats.update(test(pool,[name],tasks+extra))
                if stats[name]['gate'][5]==0:
                    break
    final = ranked(stats)
    chosen = final[0]
    dest = out/'smooth.npz'
    shutil.copyfile(paths[chosen],dest)
    report.update(final=dict(scores=stats,ranked=final,challenge=len(extra)-len(hard),retries=len(hard)),
                  selected=chosen,sha256=digest(dest),hashes={k:digest(p) for k,p in paths.items()})
    write_csv(out/'development.csv',[r for group in rows.values() for r in group])
    (out/'selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Locked',chosen,report['sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    select(args.out,args.jobs)
