"""Paired D1 Monte Carlo experiments, with separate draws for training and held-out evaluation."""
import argparse
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys

PROFILES = [None, [.92, .72, 2.5, .28]]
MAPS = ['linkHub','linkChain','linkRoll']
GOALS = {
    'train': [(15.03,-7.69), (15.83,-8.31)],
    'test': [(15.31,-7.79), (15.96,-8.18)],
    'challenge': [(15.08,-8.03), (15.76,-7.91)],
    'focus': [(14.88,-7.85),(15.39,-8.23),(15.57,-7.66),(16.02,-8.06)],
    'audit': [(14.95,-7.96),(15.44,-7.71),(15.90,-8.27)],
}
SEEDS = dict(train=14321, test=88691, challenge=79973, focus=35631, audit=62813)


def motors(split):
    rnd = Random(SEEDS[split]+421)
    def u(a,b):
        return round(rnd.uniform(a,b),6)
    return [{}]+[dict(wheelKt=u(.85,1.15),legKt=u(.85,1.15),
                      wheelResistance=u(.7,1.5),legResistance=u(.7,1.5),
                      wheelSpeed=u(.8,1.2),legSpeed=u(.8,1.2),
                      idle=u(.8,1.2),soc=u(.1,1),regen=u(0,.6),batteryR=u(.018,.045))
                 for _ in range(8 if split in ('train','focus') else 12)]


def domain(split,group):
    rng = Random(SEEDS[split]+group)
    def u(a,b):
        return round(rng.uniform(a,b),5)
    broad = split=='challenge' or (split in ('focus','audit') and group%2==1)
    mass = u(.8,1.2) if broad else u(.93,1.07)
    return dict(mass=mass,inertia=round(mass*u(.96,1.04),6),damping=u(.8,1.2),
                mu=u(.32,.72) if broad else u(.64,1.16),
                delay=rng.choice([0,1,2,3,4] if broad else [0,1]))


def jobs(split):
    test = split != 'train'
    bank = motors(split)
    group = 0
    for dt in ([60,40,60,40] if split=='focus' else [60,40]):
        for gi,(x,y) in enumerate(GOALS[split]):
            for course in (MAPS[:1] if split=='focus' else MAPS):
                actions = ['ground','jump','roll','roll+jump'] if course=='linkRoll' else ['ground','jump','step','step+jump']
                if split=='focus':
                    actions = ['ground','jump']
                variants = [1] if test else [0,1]
                for noisy in variants:
                    d = domain(split,group) if noisy else {}
                    for action in actions:
                        for profile,p in enumerate(PROFILES):
                            name = f'{split}-{group:02}-{noisy}-{action}-{profile}'
                            yield dict(name=name,x=x,y=y,map=course,dt=dt,choice=action,profile=p,preference='eco',
                                       stops=0,domain=dict(d,motors=bank))
                group += 1


def run(split,folder,workers):
    folder.mkdir(parents=True,exist_ok=True)
    specs = list(jobs(split))
    batch = folder/(split+'.jobs')
    batch.write_text(''.join(json.dumps(row)+'\n' for row in specs))
    ps = []
    for i in range(workers):
        path = folder/f'{split}-{i}.log'
        with path.open('w') as f:
            ps.append((path,subprocess.Popen(['node','d1_mac/test_route_cost.mjs','--native',
                '--jobs='+str(batch),f'--shard={i}/{workers}'],stdout=f,env=dict(os.environ,PYTHON=sys.executable))))
    codes = [p.wait() for _,p in ps]
    if any(codes):
        raise RuntimeError(codes)
    rows = [json.loads(line) for path,p in ps for line in path.read_text().splitlines()]
    assert sorted(r['name'] for r in rows)==sorted(r['name'] for r in specs)
    (folder/(split+'.jsonl')).write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'
                                                 for r in sorted(rows,key=lambda x:x['name'])))
    print(split,len(rows),'arrived',sum(r['success'] for r in rows),'as planned',sum(r['completed'] for r in rows))


def replay(folder):
    """First two development contexts, first non-nominal electrical draw."""
    folder.mkdir(parents=True,exist_ok=True)
    for key in ['old','final']:
        trials=[]
        for idx,mode in enumerate(['peak','robust']):
            row=next(r for r in jobs('test') if r['name']==f'test-{idx:02}-1-ground-0')
            row.update(name=f'test-{idx:02}',mode='energy' if key=='old' else mode,
                       choice=None,profile=None)
            row['domain']['motors']=row['domain']['motors'][1:2]
            trials.append(row)
        batch=folder/(key+'.jobs')
        batch.write_text(''.join(json.dumps(row)+'\n' for row in trials))
        with (folder/(key+'.json')).open('w') as f:
            subprocess.run(['node','d1_mac/test_route_cost.mjs','--native','--trace','--strict',
                            '--jobs='+str(batch)],stdout=f,check=True,env=dict(os.environ,PYTHON=sys.executable))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=[*SEEDS,'replay'])
    p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=5)
    args = p.parse_args()
    if args.split=='replay':
        replay(args.folder)
    else:
        run(args.split,args.folder,args.workers)
