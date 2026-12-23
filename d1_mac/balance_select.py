"""Gate on active passage, then select speed and load quality on development trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .advance_audit import cases as previous_cases
from .advance_select import TraceAudit, failures, ranked
from .advance_train import STRATA
from .balance_train import BASELINE, LIMIT, digest, motion, read, save, write_csv
from .pace_run import run_episode

SEED = 251403
KNOWN = (3353,4703,4948,4949,4954,4955,4957)


def known():
    archive = dict(previous_cases(True))
    archive.update(previous_cases())
    for i in KNOWN:
        _,speed,_,seed,x = archive[i]
        yield 'focus',seed,speed,x


def development(extra=False):
    rng = np.random.default_rng(SEED+int(extra))
    for band,(lo,hi,_) in STRATA.items():
        n = (10 if extra else 5) if band=='low' else (8 if extra else 4)
        for seed in (41,42,43):
            order = rng.permutation(n)
            for i in range(n):
                v = lo+(hi-lo)*(i+rng.random())/n
                x = -.35+.70*(int(order[i])+rng.random())/n
                if extra and i in (0,n-1):
                    v = lo if i==0 else hi-1.e-6
                if extra and band=='focus' and 2<=i<=4:
                    v = rng.uniform(.586,.600)
                yield band,seed,v,x


def evaluate(task):
    path,(band,seed,v,x),stage = task
    row,steps,_ = run_episode(path,seed,v,x,audit_type=TraceAudit)
    data = motion(row,steps,row.pop('xs'))
    return dict(name=path.stem,stage=stage,band=band,seed=seed,speed=v,x=x,**data)


def summarize(rows):
    gate = []
    for test in (lambda r:r['active'] and r['park'],lambda r:r['hit'],
                 lambda r:r['air']>=32 and r['support']>=40):
        deficits = [sum(not test(r) for r in rows if r['band']==b) for b in STRATA]
        gate.extend((max(deficits),sum(deficits)))
    data = {}
    for band in STRATA:
        group = [r for r in rows if r['band']==band and r['stage'] in ('screen','challenge')]
        good = [r for r in group if r['hit']]
        stats = data[band] = dict(n=len(group),valid=len(good))
        if not good:
            continue
        for k in ('bias','std','span','pitch','rear','front','front1','up','gap','peak'):
            stats[k] = float(np.mean([r[k] for r in good]))
        stats['abs_bias'] = float(np.mean([abs(r['bias']) for r in good]))
        stats['worst'] = max(abs(r['bias']) for r in good)
    terms = {}
    if all(s['valid'] for s in data.values()):
        lo,mi,fo = (data[b] for b in ('low','mid','focus'))
        terms = dict(front=lo['front']/12.,gap=lo['gap']/30.,
                     rear=lo['rear']/18.+max(0.,lo['rear']-9.)/6.,
                     load=lo['up']/28.+(mi['up']+fo['up'])/240.,
                     ripple=155.*lo['std']+3.*lo['span'],
                     posture=1.3*mi['pitch']+.75*fo['pitch']+max(0.,lo['pitch']-14.2),
                     pace=sum(.18*s['abs_bias']+.14*max(0.,s['worst']-6.) for s in data.values())
                          + .26*abs(lo['bias']))
    return dict(gate=gate,bands=data,terms=terms,cost=sum(terms.values()) if terms else 1.e6)


def calibration(w):
    # Low wheel trim and rear preparation can alter the front/rear load split.
    # Leave the fast endpoint exactly as published by the advance policy.
    for trim in (.08,.15,.22,.29):
        for prep in (-.012,0.,.012):
            candidate = w.copy()
            candidate[0,2::3,3:] -= trim
            candidate[1,2::3,3:] -= .36*trim
            candidate[0,4,4] += prep/LIMIT[4]
            yield f'trim{round(trim*100)}-rear{round(prep*1000):+d}',candidate


def select(out,jobs):
    train = out/'train'
    cfg = json.loads((train/'training.json').read_text())
    paths = {p.stem:p for p in sorted(train.glob('policy-*.npz'))}
    if cfg['baseline_sha256']!=digest(BASELINE) or f"policy-{cfg['updates']:03}" not in paths:
        raise ValueError('Previous policy changed or training incomplete')
    candidates = out/'candidates'
    candidates.mkdir(exist_ok=True)
    hard = failures(out)
    screen = [('screen',s) for s in development()]+[('known',s) for s in known()]
    extra = [('challenge',s) for s in development(True)]+[('retry',s) for s in hard]
    report = dict(seed=SEED,challenge_seed=SEED+1,baseline_sha256=digest(BASELINE),known=KNOWN)
    rows = {}
    def test(pool,names,suite):
        scores = {}
        for name in names:
            group = rows.setdefault(name,[])
            group.extend(pool.map(evaluate,[(paths[name],spec,stage) for stage,spec in suite]))
            s = scores[name] = summarize(group)
            print(suite[0][0],name,s['gate'],round(s['cost'],4),*[
                  round(s['bands'][b].get(k,0.),4) for b,k in [('low','front'),('low','rear'),
                  ('low','std'),('low','bias'),('low','pitch'),('mid','pitch'),('focus','pitch')]],flush=True)
        write_csv(out/'development.csv',[r for g in rows.values() for r in g])
        return scores
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        scores = test(pool,list(paths),screen)
        parent = report['parent'] = ranked(scores)[0]
        variants = []
        for name,w in calibration(read(paths[parent])):
            paths[name] = candidates/(name+'.npz')
            save(paths[name],w)
            variants.append(name)
        scores.update(test(pool,variants,screen))
        order = ranked(scores)
        report['screen'] = dict(scores=scores,ranked=order,cases=len(screen))
        top = list(dict.fromkeys(order[:4]+[parent]))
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
    dest = out/'balance.npz'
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
