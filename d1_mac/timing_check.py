"""Development checks for PPO checkpoints. The separate paired benchmark stays frozen."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import shutil
import numpy as np
from .mixed import course, episode, DT, START
from .timing import TimingDriver
from .mixed_eval import write_csv


def validation(slow=False):
    yield 'regression','stairs',.60,43,.083,-.17
    if slow:
        yield 'slow-probe','stairs',.45,43,.083,0.
    for i,speed in enumerate((.45,.485,.515,.55,.59,.635,.665,.705,.745,.80)):
        for j,x in enumerate((-.018,.093)):
            yield 'development','stairs',speed,41+(i+j)%3,x,.11 if j else -.085
        yield 'development','single',speed,41+i%3,.052,.08


def check(task):
    weights,(split,kind,speed,seed,x,offset),d435 = task
    world = course(kind,offset=offset,d435=d435)
    driver = TimingDriver(seed,weights,d435=d435)
    row,detail,_ = episode(world,driver,speed,START+round((5. if kind=='stairs' else 3.8)/speed/DT),x)
    return dict(checkpoint=weights.stem,split=split,kind=kind,seed=seed,**row,
                min_lift_mm=min(r[k+'_pre_mm'] for k in ('front','rear') for r in detail))


def select(rows):
    """Rank on development data. The low-speed pass also checks pitch and both regressions."""
    names = sorted({r['checkpoint'] for r in rows if r['checkpoint']!='initial'})
    def rank(name):
        group = [r for r in rows if r['checkpoint']==name and r['split']=='development']
        probes = [r for r in rows if r['checkpoint']==name and r['split']=='slow-probe']
        valid = not probes or all(int(r['active_pass']) for r in rows
                                  if r['checkpoint']==name and r['split']!='development')
        return (valid,sum(int(r['park_pass']) for r in group),
                sum(int(r['active_pass']) for r in group),
                -max(float(r['max_pitch_deg']) for r in group) if probes else int(name.split('-')[-1]))
    return max(names,key=rank)


def average(weights,destination):
    from task_a.tools.d1g2_taska_timing import TimingPolicy, SCHEMA
    actors = [TimingPolicy(w) for w in weights]
    np.savez(destination,schema=SCHEMA,
             weight=np.mean([a.weight for a in actors],axis=0),
             bias=np.mean([a.bias for a in actors],axis=0))


def validate(weights,out,jobs,chosen=None,slow=False,*,d435=False):
    weights = list(weights)
    if slow:
        # Reproduce both candidate averages evaluated during low-speed development.
        out.parent.mkdir(parents=True,exist_ok=True)
        for group in ([w for w in weights if w.stem in ('policy-010','policy-015')],weights.copy()):
            if len(group)<2:
                continue
            dest = out.parent/f'average-{len(group)}.npz'
            if dest not in weights:
                average(group,dest)
                weights.append(dest)
    data = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for w in weights:
            batch = list(pool.map(check,[(w,c,d435) for c in validation(slow)]))
            data.extend(batch)
            hard = batch[0]
            batch = [r for r in batch if r["split"]!="slow-probe"]
            print(w.name,'old stall',hard['park_pass'],hard['active_pass'],
                  'development',*(sum(r[k] for r in batch[1:]) for k in
                  ('park_pass','active_pass','steps_active')),'min lift mm',
                  round(np.mean([r['min_lift_mm'] for r in batch[1:]]),1),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    write_csv(out,data)
    if chosen:
        best = select(data)
        shutil.copyfile(next(w for w in weights if w.stem==best),chosen)
        print('Selected',best,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('weights',type=Path,nargs='+')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--chosen',type=Path)
    parser.add_argument('--slow',action='store_true',help='Also require the slow regression to pass')
    parser.add_argument('--d435',action='store_true')
    args = parser.parse_args()
    validate(args.weights,args.out,args.jobs,args.chosen,args.slow,d435=args.d435)
