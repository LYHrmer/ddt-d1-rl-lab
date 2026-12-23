"""Replay the same command, start and terrain with and without active legs or depth."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

from .mixed import Driver, episode, course, START, DT


def cases():
    # Vary the true locations independently of the nominal forward command.
    for kind in ('mixed','stairs','plain'):
        for speed in (.45,.50,.60,.70,.80):
            for layout,shift,grade in [(203,-.17,3.5),(204,.0,4.),(205,.19,4.5)]:
                yield kind,speed,layout,shift,grade


def run(case):
    kind,speed,layout,shift,grade = case
    world = course(kind,seed=layout,grade=grade,offset=shift)
    # Fixed drive duration per route and speed. Neither stopping nor success
    # is used by the lift controller to decide when to switch or retract.
    stop = START+round((5.0 if kind=='stairs' else 8.5)/speed/DT)
    modes = ('auto',) if kind=='plain' else ('auto','wheels','blind')
    tests = [(42,.0)] if kind=='plain' else [(41,-.073),(42,.0),(43,.083)]
    rows,risers = [],[]
    for seed,x in tests:
        for mode in modes:
            row,detail,_ = episode(world,Driver(seed,mode),speed,stop,x)
            key = dict(kind=kind,layout=layout,offset=shift,grade_deg=grade if kind!='stairs' else 0.,
                       seed=seed,start=x,speed=speed,mode=mode)
            rows.append({**key,**row})
            risers.extend({**key,**edge} for edge in detail)
    return rows,risers


def write_csv(dest,rows):
    with dest.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def evaluate(out, jobs=1):
    out.mkdir(exist_ok=True,parents=True)
    rows,details = [],[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,(part,events) in enumerate(pool.map(run,cases())):
            rows.extend(part)
            details.extend(events)
            print(i+1,part[0]['kind'],part[0]['speed'],sum(x['active_pass'] for x in part),flush=True)
    write_csv(out/'episodes.csv',rows)
    write_csv(out/'risers.csv',details)
    results = {}
    for kind,mode in dict.fromkeys((r['kind'],r['mode']) for r in rows):
        part = [r for r in rows if r['kind']==kind and r['mode']==mode]
        counts = {key:sum(r[key] for r in part) for key in
                  ('clean','complete','park_pass','steps_passed','steps_active','active_pass')}
        counts.update(n=len(part), triggered=sum(r['bursts']>0 for r in part),
                      max_pitch_deg=max(r['max_pitch_deg'] for r in part))
        results.setdefault(kind,{})[mode] = counts
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(results,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=1)
    args = parser.parse_args()
    evaluate(args.out,args.jobs)
