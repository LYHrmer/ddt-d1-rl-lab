"""Freeze one drive policy on development trials, known failures and training retries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .advance_select import failures, ranked
from .balance_diagnose import grid
from .balance_select import known as previous
from .drive_train import (BASELINE, BANDS, DriveAudit, LIMIT, digest, motion,
                          read, save, write_csv)
from .pace_run import run_episode

SEED = 261403
PILOT = 261405


def known():
    yield from previous()
    for i,(_,seed,v,x) in enumerate(grid()):
        if i in (0,3,12):  # Published delays on the previous 5 x 5 sweep.
            yield 'focus',seed,v,x


def development(extra=False):
    rng = np.random.default_rng(SEED+int(extra))
    for band,(lo,hi,_) in BANDS.items():
        n = (12 if extra else 6) if band=='low' else (8 if extra else 3)
        for seed in (41,42,43):
            order = rng.permutation(n)
            for i in range(n):
                v = lo+(hi-lo)*(i+rng.random())/n
                x = -.35+.70*(int(order[i])+rng.random())/n
                if extra and i in (0,n-1):
                    v = lo if i==0 else hi-1.e-6
                yield band,seed,v,x


def evaluate(task):
    path,(band,seed,v,x),stage = task
    row,steps,_ = run_episode(path,seed,v,x,audit_type=DriveAudit)
    data = motion(row,steps,row.pop('xs'))
    return dict(name=path.stem,stage=stage,band=band,seed=seed,speed=v,x=x,**data)


def stats(group):
    good = [r for r in group if r['hit']]
    result = dict(n=len(group),valid=len(good))
    if not good:
        return result
    for k in ('bias','std','span','pitch','rear','front','up','instant_gap','load_gap',
              'dx2','wheel2','up2','rear2_ms','jx3','maximum'):
        result[k] = float(np.mean([r[k] for r in good]))
    result['abs_bias'] = float(np.mean([abs(r['bias']) for r in good]))
    result['worst'] = max(abs(r['bias']) for r in good)
    result['outside5'] = sum(abs(r['bias'])>5 for r in good)/len(good)
    result['lag'] = float(np.mean([max(0.,1.-r['dx2']/(180.*r['speed']))+
                                   max(0.,1.-r['wheel2']/(270.*r['speed'])) for r in good]))
    return result


def low_cost(b):
    if not b['valid']:
        return 1.e6
    return (b['abs_bias']+.35*abs(b['bias'])+4.*b['outside5']+.4*max(0.,b['worst']-5.)
            +.20*b['rear']+.32*max(0.,b['rear']-8.)+.055*b['front']+.07*b['up']
            +.09*b['instant_gap']+.04*b['load_gap']+2.*b['span']+255.*b['std']
            +230.*max(0.,b['std']-.143)+.7*max(0.,b['pitch']-14.))


def summarize(rows):
    gate = []
    for test in (lambda r:r['active'] and r['park'], lambda r:r['hit'],
                 lambda r:r['air']>=32 and r['support']>=40):
        deficits = [sum(not test(r) for r in rows if r['band']==b) for b in BANDS]
        gate.extend((max(deficits),sum(deficits)))
    bands = {b:stats([r for r in rows if r['band']==b and r['stage'] in ('screen','challenge')])
             for b in BANDS}
    terms = {}
    if all(b['valid'] for b in bands.values()):
        mi,fo = bands['mid'],bands['focus']
        terms = dict(low=low_cost(bands['low']), posture=mi['pitch']+.45*fo['pitch']
                     +1.3*max(0.,mi['pitch']-13.45)+.7*max(0.,fo['pitch']-13.32),
                     pace=.42*(mi['abs_bias']+fo['abs_bias'])+mi['outside5']+fo['outside5'],
                     propulsion=4.*mi['lag']+6.*fo['lag']+.05*(mi['up2']+fo['up2'])
                     +.01*(mi['rear2_ms']+fo['rear2_ms']))
    return dict(gate=gate,bands=bands,terms=terms,cost=sum(terms.values()) if terms else 1.e6)


def trims(base):
    # Local wheel feedback, camera distance and leg residuals in physical units.
    rng = np.random.default_rng(PILOT)
    for i in range(24):
        noise = np.zeros_like(base)
        noise[0,2::3] = rng.standard_normal((2,10))*np.array([.22,.34,.38]+[.26]*7)
        noise[0,[0,1,3,4],:] = rng.standard_normal((4,10))*np.array(
            [.006,.004,.004,.007,.010,.008,.003,.003,.003,.003])
        for sign in (1,-1):
            yield f'trim-{i:02d}-{int(sign>0)}',base+sign*noise/LIMIT[None,:,None]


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
    pilot = [pair for i,pair in enumerate(screen) if pair[1][0]=='low' and i%6<4]
    rest = [pair for pair in screen if pair not in pilot]
    extra = [('challenge',s) for s in development(True)]+[('retry',s) for s in hard]
    report = dict(seed=SEED,challenge_seed=SEED+1,pilot_seed=PILOT,
                  baseline_sha256=digest(BASELINE),known=list(known()))
    rows = {}
    def test(names,suite):
        tasks = [(paths[name],spec,stage) for name in names for stage,spec in suite]
        for r in pool.map(evaluate,tasks):
            rows.setdefault(r['name'],[]).append(r)
        write_csv(out/'development.csv',[r for g in rows.values() for r in g])
        scores = {name:summarize(rows[name]) for name in names}
        for k in ranked(scores)[:8]:
            s = scores[k]
            print(suite[0][0],k,s['gate'],round(s['cost'],4),*[
                  round(s['bands'][b].get(t,0.),4) for b,t in [('low','front'),('low','rear'),
                  ('low','std'),('low','bias'),('low','instant_gap'),('mid','pitch'),('focus','pitch')]],flush=True)
        return scores
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        scores = test(list(paths),screen)
        parent = report['parent'] = ranked(scores)[0]
        variants = []
        for name,w in trims(read(paths[parent])):
            paths[name] = candidates/(name+'.npz')
            save(paths[name],w)
            variants.append(name)
        result = test(variants,pilot)
        small = {k:dict(gate=s['gate'],cost=low_cost(s['bands']['low'])) for k,s in result.items()}
        leaders = ranked(small)[:7]
        report['pilot'] = dict(scores=small,ranked=ranked(small),count=len(pilot))
        print('Promoted',leaders,flush=True)
        scores.update(test(leaders,rest))
        order = ranked(scores)
        report['screen'] = dict(scores=scores,ranked=order,cases=len(screen))
        top = list(dict.fromkeys(order[:4]+[parent]))
        final = test(top,extra)
        if not any(not any(s['gate']) for s in final.values()):
            for name in order:
                if name in top or any(scores[name]['gate']):
                    continue
                final.update(test([name],extra))
                if not any(final[name]['gate']):
                    break
    order = ranked(final)
    chosen = order[0]
    dest = out/'drive.npz'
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
