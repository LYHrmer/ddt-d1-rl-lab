"""Freeze one shared controller after stratified screening and a harder second pass."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode
from .split_audit import SupportAudit, annotate
from .split_policy import BASELINE, save
from .split_train import BANDS

DEV_SEED = 240604


def development(extra=False):
    rng = np.random.default_rng(DEV_SEED+int(extra))
    # Endpoints are deliberate tests, with new distances. The second pass places
    # one third of each stratum within 8% of a band boundary.
    n = 18 if extra else 8
    for band,(low,high) in BANDS.items():
        for p1 in (41,42,43):
            bins = rng.permutation(n)
            for i in range(n):
                a = (i+rng.random())/n
                if not extra and i in (0,n-1):
                    a = float(i>0)
                if extra and i<3:
                    a *= .48
                if extra and i>=n-3:
                    a = 1.-(1.-a)*.48
                speed = min(float(high if band=='fast' else np.nextafter(high,low)),low+(high-low)*a)
                x = .35-.70*(int(bins[i])+rng.random())/n
                yield band,p1,speed,x


def evaluate(task):
    path, (band,p1,speed,x), stage = task
    row,steps,_ = run_episode(path,p1,speed,x,audit_type=SupportAudit)
    annotate(row,steps)
    return dict(policy=path.stem,stage=stage,band=band,seed=p1,speed=speed,x=x,
                active=row['active_pass'],park=row['park_pass'],hit=row['active_traverse_within_10pct'],
                over=row['overspeed'],actual=row['traverse_mps'],bias=row['bias_pct'],
                rmse=row['traverse_rmse_mps'],normal=row['total_impulse_ns'],
                upward=row['upward_impulse_ns'],pitch=row['max_pitch_deg'],
                air=min(s[a+'_command_air_ms'] for s in steps for a in ('front','rear')),
                support=min(s[a+'_support_ms'] for s in steps for a in ('front','rear')),
                missed=row['missed_steps'])


def summary(rows):
    detail = {}
    for b in BANDS:
        g = [r for r in rows if r['band']==b]
        s = {k:sum(r[k] for r in g) for k in ('active','park','hit','over')}
        s.update(n=len(g),support=sum(r['support']>=20 for r in g),
                 weakest_air=min(r['air'] for r in g))
        for k in ('rmse','normal','upward','pitch','bias'):
            vals = [r[k] for r in g if r[k] is not None and r['active']]
            s[k] = float(np.mean(vals)) if vals else None
        s['abs_pct'] = float(np.mean([abs(r['bias']) for r in g if r['active']])) if s['active'] else None
        detail[b] = s
    groups = list(detail.values())
    # Minimize the worst stratum before totals so a strong fast band cannot mask low-speed misses.
    safety = []
    for k in ('active','park','support','hit'):
        failures = [s['n']-s[k] for s in groups]
        safety.extend([max(failures),sum(failures)])
    def norm(k, unit):
        if any(s[k] is None for s in groups):
            return 1e3
        values = [s[k]/unit for s in groups]
        return float((max(values)+np.mean(values))/2.)
    objectives = dict(relative=norm('abs_pct',10.),instant=norm('rmse',.16),
                      support=norm('upward',120.),normal=norm('normal',150.),pitch=norm('pitch',16.))
    cost = sum(objectives.values())
    return dict(bands=detail,safety=safety,objectives=objectives,cost=cost)


def dominates(a,b):
    x,y = a['objectives'],b['objectives']
    return all(x[k]<=v for k,v in y.items()) and any(x[k]<v for k,v in y.items())


def rank(stats):
    """Lexicographic safety and speed gates, Pareto front, then normalized tie-break."""
    for name,s in stats.items():
        s['dominated'] = any(dominates(v,s) for v in stats.values() if v['safety']==s['safety'])
    return sorted(stats, key=lambda k:(stats[k]['safety'],stats[k]['dominated'],stats[k]['cost'],k))


def read(path):
    with np.load(path,allow_pickle=False) as d:
        return np.concatenate([d[k].ravel() for k in ('drive','legs','timing')])


def select(out,jobs):
    folder = out/'train'
    cfg = json.loads((folder/'training.json').read_text())
    if cfg['baseline'] != digest(BASELINE):
        raise ValueError('Training baseline changed')
    checks = sorted(folder.glob('policy-*.npz'))
    if not checks or checks[-1].stem != f"policy-{cfg['updates']:03}":
        raise ValueError('Missing final checkpoint')
    choices = {p.stem:p for p in [folder/'initial.npz', *checks]}
    if len(checks)>=4:
        choices['late_mean'] = folder/'late_mean.npz'
        save(choices['late_mean'],np.mean([read(p) for p in checks[-4:]],axis=0))
    rows = {k:[] for k in choices}
    log = dict(baseline=cfg['baseline'],dev_seed=DEV_SEED,extra_seed=DEV_SEED+1)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        names = list(choices)
        for stage in ('screen','challenge'):
            cases = list(development(stage=='challenge'))
            stats = {}
            for name in names:
                rows[name].extend(pool.map(evaluate, [(choices[name],case,stage) for case in cases]))
                s = stats[name] = summary(rows[name])
                print(stage,name,s['safety'],round(s['cost'],4),
                      [(b['active'],b['hit'],round(b['normal'] or 0,1)) for b in s['bands'].values()],flush=True)
            order = rank(stats)
            log[stage] = dict(additional=len(cases),scores=stats,ranked=order)
            names = order[:4]
    write_csv(out/'development.csv',[r for group in rows.values() for r in group])
    chosen = names[0]
    dest = out/'split.npz'
    shutil.copyfile(choices[chosen],dest)
    log.update(selected=chosen,sha256=digest(dest),hashes={k:digest(p) for k,p in choices.items()})
    (out/'selection.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n')
    print('Selected',chosen,log['sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    select(args.out,args.jobs)
