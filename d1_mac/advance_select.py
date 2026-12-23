"""Select only on development trials, the known stall and training retries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .advance_policy import BASELINE, save
from .advance_train import MotionAudit, motion, STRATA
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode
from .smooth_diagnose import neighborhood
from .smooth_select import failures

SEED = 251303


class TraceAudit(MotionAudit):
    def metrics(self,p,term):
        return dict(super().metrics(p,term), xs=self.xs)


def evaluate(task):
    path,(band,seed,v,x),stage = task
    row,steps,_ = run_episode(path,seed,v,x,audit_type=TraceAudit)
    data = motion(row,steps,row.pop('xs'))
    return dict(name=path.stem,stage=stage,band=band,seed=seed,speed=v,x=x,**data)


def development(extra=False):
    rng = np.random.default_rng(SEED+int(extra))
    n = 9 if extra else 4
    for band,(lo,hi,_) in STRATA.items():
        for seed in (41,42,43):
            order = rng.permutation(n)
            for i in range(n):
                v = lo+(hi-lo)*(i+rng.random())/n
                x = -.35+.70*(int(order[i])+rng.random())/n
                if extra and i in (0,n-1):
                    v = lo if i==0 else hi-1.e-6
                if band=='focus' and extra and 2<=i<=4:
                    x = rng.uniform(-.02,.14)
                yield band,seed,v,x


def summarize(rows):
    gate = []
    for test in (lambda r:r['active'] and r['park'],lambda r:r['hit'],
                 lambda r:r['air']>=32 and r['support']>=40):
        deficits = [sum(not test(r) for r in rows if r['band']==b) for b in STRATA]
        gate.extend((max(deficits),sum(deficits)))
    data = {}
    for band in STRATA:
        group = [r for r in rows if r['band']==band and r['stage'] in ('screen','challenge')]
        good = [r for r in group if r['hit'] and r['dx2'] is not None]
        stats = data[band] = dict(n=len(group),valid=len(good))
        if not good:
            continue
        for k in ('bias','std','pitch','rear','up','dx2','up2','edge2'):
            stats[k] = float(np.mean([r[k] for r in good]))
        stats['abs_bias'] = float(np.mean([abs(r['bias']) for r in good]))
        stats['slow'] = float(np.mean([max(0.,1.-r['dx2']/(180.*r['speed'])) for r in good]))
    terms = {}
    if all(s['valid'] for s in data.values()):
        low = data['low']
        terms = dict(rear=low['rear']/18.,pitch=1.4*max(0.,low['pitch']-14.1),
                     ripple=95.*max(0.,low['std']-.146),
                     pace=.32*low['abs_bias']+.13*(data['mid']['abs_bias']+data['focus']['abs_bias']),
                     propulsion=7.*data['focus']['slow']+2.*data['mid']['slow'],
                     load=data['focus']['up2']/10.+sum(r['up'] for r in data.values())/350.)
    return dict(gate=gate,bands=data,terms=terms,cost=sum(terms.values()) if terms else 1.e6)


def ranked(scores):
    return sorted(scores,key=lambda name:(scores[name]['gate'],scores[name]['cost'],name))


def calibration(weight):
    """Vary the low endpoint and the gain on camera-relative wheel features only."""
    with np.load(BASELINE,allow_pickle=False) as f:
        original = f['smooth'][0]
    for keep in (1.,.70,.45):
        for trim in (0.,.05,.10,.15):
            if keep==1. and trim==0.:
                continue
            trial = weight.copy()
            trial[0] = keep*trial[0]+(1.-keep)*original
            trial[0,2::3,3:] -= trim
            trial[1,2::3,3:] -= .6*trim
            yield f'keep{round(100*keep)}-trim{round(100*trim)}',trial


def select(out,jobs):
    train = out/'train'
    cfg = json.loads((train/'training.json').read_text())
    paths = {p.stem:p for p in sorted(train.glob('policy-*.npz'))}
    if cfg['baseline_sha256']!=digest(BASELINE) or f"policy-{cfg['updates']:03}" not in paths:
        raise ValueError('Previous policy changed or training incomplete')
    candidates = out/'candidates'
    candidates.mkdir(exist_ok=True)
    hard = failures(out)
    screen = [('screen',s) for s in development()]+[('known',next(neighborhood()))]
    extra = [('challenge',s) for s in development(True)]+[('retry',s) for s in hard]
    report = dict(seed=SEED,challenge_seed=SEED+1,baseline_sha256=digest(BASELINE))
    rows = {}
    def test(pool,names,suite):
        scores = {}
        for name in names:
            group = rows.setdefault(name,[])
            group.extend(pool.map(evaluate,[(paths[name],spec,stage) for stage,spec in suite]))
            s = scores[name] = summarize(group)
            print(suite[0][0],name,s['gate'],round(s['cost'],4),*[
                  round(s['bands'][b].get(k,0.),4) for b,k in [('low','pitch'),('low','std'),
                  ('low','rear'),('low','bias'),('focus','dx2'),('focus','bias')]],flush=True)
        write_csv(out/'development.csv',[r for g in rows.values() for r in g])
        return scores
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        scores = test(pool,list(paths),screen)
        parent = report['parent'] = ranked(scores)[0]
        with np.load(paths[parent],allow_pickle=False) as f:
            weights = f['advance']
        variants = []
        for name,w in calibration(weights):
            paths[name] = candidates/(name+'.npz')
            save(paths[name],w)
            variants.append(name)
        scores.update(test(pool,variants,screen))
        order = ranked(scores)
        report['screen'] = dict(scores=scores,ranked=order,cases=len(screen))
        top = list(dict.fromkeys(order[:3]+[parent]))
        final = test(pool,top,extra)
        if not any(s['gate'][5]==0 for s in final.values()):
            for name in order:
                if name in top or scores[name]['gate'][5]:
                    continue
                final.update(test(pool,[name],extra))
                if final[name]['gate'][5]==0:
                    break
    order = ranked(final)
    chosen = order[0]
    dest = out/'advance.npz'
    shutil.copyfile(paths[chosen],dest)
    report.update(final=dict(scores=final,ranked=order,challenge=len(extra)-len(hard),retries=len(hard)),
                  selected=chosen,sha256=digest(dest),hashes={k:digest(p) for k,p in paths.items()})
    (out/'selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Locked',chosen,report['sha256'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    args = parser.parse_args()
    select(args.out,args.jobs)
