"""Independent selection, paired holdout and replay selection for the six D1 contrasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .ablation_train import ARMS, CHECKS, SEEDS, save, schedule
from .ablation_stats import write_summary
from .mixed_eval import write_csv
from .pace_run import BASE, run_episode
from .pace_select import summarize, rank
from .pace_audit import annotate
from .d435_run import digest
from .timing_train import stair_case

DEV, TEST = 130491, 130492
ALL = (*ARMS,'no_dev')
LABELS = dict(no_feedback='单次修正',no_residual='直接动作',old_reward='旧奖励',
              no_hard='无困难采样',no_curriculum='打散课程',no_dev='训练集选模')
BANDS = ((.75,.80,4),(.55,.75,2),(.45,.55,2))


def cases(split):
    if split not in ('dev','test'):
        raise ValueError(split)
    rng = np.random.default_rng(DEV if split=='dev' else TEST)
    bands = BANDS if split=='dev' else ((.75,.80,24),(.45,.75,16))
    for lo,hi,n in bands:
        for seed in (41,42,43):
            for _ in range(n):
                v,x = stair_case(rng,(lo,hi))
                yield seed,v,x


def seen(seed):
    # Only sample ordinary, actually explored starts, never trajectory branches.
    fresh = [(p,v,x) for row in schedule(seed)[0]
             for i,(v,x,p,*_) in enumerate(row) if i%4!=3]
    rng = np.random.default_rng([seed,9])
    for lo,hi,n in BANDS:
        for p in (41,42,43):
            group = [t for t in fresh if t[0]==p and lo<=t[1]<hi]
            for i in rng.choice(len(group),n,replace=False):
                yield group[i]


def pool_paths(root, arm):
    paths = [root/f'{arm}-{n}.npz' for n in CHECKS]
    mean = root/f'{arm}-mean.npz'
    with np.load(paths[0]) as first, np.load(paths[-1]) as last:
        save(mean,.5*(first['pace']+last['pace']),arm)
    return paths+[mean]


def selection_run(task):
    path, (p,v,x) = task
    row, steps, _ = run_episode(path,p,v,x)
    a,b = (sum(s[axle+'_impulse_ns'] for s in steps) for axle in ('front','rear'))
    speed = row['traverse_mps']
    return dict(candidate=path.name,seed=p,speed=v,start=x,active=row['active_pass'],
                parked=row['park_pass'],complete=row['complete'],steps=row['steps_active'],
                passed=row['steps_passed'],pitch=row['max_pitch_deg'],
                min_support=min(s[ax+'_support_ms'] for s in steps for ax in ('front','rear')),
                front=a,rear=b,total=a+b,actual=speed,rmse=row['traverse_rmse_mps'],
                within=int(speed is not None and abs(speed/v-1.)<=.10),
                track_error=abs(speed-v) if speed is not None else None)


def select(out,jobs):
    if not (out/'train/training.json').is_file():
        raise ValueError('Complete matched training first')
    weights = out/'weights'
    weights.mkdir(exist_ok=True)
    selections, rows = [], []
    dev = list(cases('dev'))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for seed in SEEDS:
            root = out/'train'/str(seed)
            paths = {arm:pool_paths(root,arm) for arm in ARMS}
            for arm in ALL:
                in_sample = arm=='no_dev'
                starts = list(seen(seed)) if in_sample else dev
                options = paths['full' if in_sample else arm]
                trials = list(pool.map(selection_run,[(path,k) for path in options for k in starts]))
                stats = {}
                for path in options:
                    batch = [r for r in trials if r['candidate']==path.name]
                    s = summarize(batch)
                    # Break otherwise uninformative ties on partial rollouts.
                    stats[path.name] = dict(**s,steps=sum(r['steps'] for r in batch),
                                            passed=sum(r['passed'] for r in batch),sha256=digest(path))
                best = max(options,key=lambda p:(rank(stats[p.name]),stats[p.name]['steps'],
                                                  stats[p.name]['passed']))
                dest = weights/f'{seed}-{arm}.npz'
                shutil.copyfile(best,dest)
                rows.extend(dict(train_seed=seed,arm=arm,**r) for r in trials)
                selections.append(dict(train_seed=seed,arm=arm,selected=best.name,source='seen' if in_sample else 'dev',
                                       sha256=digest(dest),stats=stats))
                print(seed,arm,best.name,stats[best.name]['active'],flush=True)
    write_csv(out/'development.csv',rows)
    (out/'selection.json').write_text(json.dumps(dict(dev_seed=DEV,starts=24,selections=selections),
                                                indent=2,allow_nan=False)+'\n')


def measure(task):
    path, case, train_seed, arm, (p,v,x) = task
    row,steps,_ = run_episode(path,p,v,x)
    annotate(row,steps)
    meta = dict(case=case,split='fast' if v>=.75 else 'standard', train_seed=train_seed,
                arm=arm,seed=p,speed=v,start=x)
    return meta|row, [meta|s for s in steps]


def audit(out,jobs):
    selections = json.loads((out/'selection.json').read_text())['selections']
    frozen = {out/'weights'/f"{r['train_seed']}-{r['arm']}.npz":r['sha256'] for r in selections}
    if len(frozen)!=len(SEEDS)*len(ALL) or any(digest(p)!=h for p,h in frozen.items()):
        raise ValueError('Missing or altered frozen weights')
    arms = [(out/'weights'/f'{s}-{a}.npz',s,a) for s in SEEDS for a in ALL]
    # The published long run and its precursor are context only, never counted as training repeats.
    arms += [(BASE,0,'clearance'),(BASE.parent.parent/'pace/pace.npz',0,'published')]
    trials = list(enumerate(cases('test'),3694))
    rows, steps, references = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [(path,i,s,a,k) for i,k in trials for path,s,a in arms]
        for row,risers in pool.map(measure,tasks):
            if row['train_seed']:
                rows.append(row)
                steps.extend(risers)
            else:
                references.append(row)
                if row['arm']=='published' and (row['case']-3693)%10==0:
                    print('Audited',row['case']-3693,'approaches',flush=True)
    if any(digest(p)!=h for p,h in frozen.items()):
        raise RuntimeError('Policy changed during paired audit')
    for name,group in (('episodes',rows),('risers',steps),('references',references)):
        write_csv(out/(name+'.csv'),group)
    info = dict(holdout_seed=TEST,cases=len(trials),rollouts=len(tasks),
                references={a:digest(p) for p,s,a in arms if not s},
                selection_sha256=digest(out/'selection.json'))
    (out/'audit.json').write_text(json.dumps(info,indent=2)+'\n')
    write_summary(out)


def replay_manifest(out):
    """Select a central high-speed rollout using only the full model's data."""
    with (out/'episodes.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split']=='fast' and
                r['arm']=='full' and int(r['active_pass'])]
    if not rows:
        raise ValueError('No active full-policy approach to replay')
    cols = ('speed','traverse_mps','traverse_rmse_mps','total_impulse_ns')
    arr = np.asarray([[float(r[k]) for k in cols] for r in rows])
    q1,median,q3 = np.percentile(arr,[25,50,75],axis=0)
    idx = np.argmin(np.abs((arr-median)/np.maximum(q3-q1,1e-8)).sum(axis=1))
    row = rows[idx]
    prefix = 'weights/'+row['train_seed']+'-'
    comparisons = ['old_reward','no_feedback','no_residual','no_hard','no_curriculum','no_dev']
    manifest = dict(case=int(row['case']),speed=float(row['speed']),x=float(row['start']),
                    seed=int(row['seed']),train_seed=int(row['train_seed']),full=prefix+'full.npz',
                    variants=[dict(id=a,label=LABELS[a],weights=prefix+a+'.npz') for a in comparisons])
    (out/'replay.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('Replay',manifest['case'],manifest['train_seed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--mode',choices=('all','select','audit','replay'),default='all')
    args=parser.parse_args()
    if args.mode in ('all','select'):
        select(args.out,args.jobs)
    if args.mode in ('all','audit'):
        audit(args.out,args.jobs)
    if args.mode in ('all','audit','replay'):
        replay_manifest(args.out)
