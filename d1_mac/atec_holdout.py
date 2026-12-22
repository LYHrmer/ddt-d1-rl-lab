"""Test other speeds and locations on the same 4 cm obstacle without tuning."""
import argparse
import csv
from pathlib import Path
from .atec_bridge import episode, Plant, scene, Actor, load_base, PUBLISHED


def evaluate(out,weights=PUBLISHED):
    out.mkdir(exist_ok=True,parents=True)
    p = Plant(scene())
    rows = []
    for seed in (41,42,43):
        base = load_base(weights/f'p0-{seed}.npz')
        actor = Actor(weights/f'p1-{seed}.npz')
        for mode in ('p1','reference'):
            for speed in (.47,.54,.58,.66,.73):
                for x0 in (1.06,1.24,1.50):
                    row,_,_ = episode(p,base,actor,mode,x0,speed)
                    rows.append(dict(seed=seed,**row))
    with (out/'holdout.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for mode in ('p1','reference'):
        part = [r for r in rows if r['mode']==mode]
        print(mode, len(part), sum(r['park_pass'] for r in part),sum(r['active_pass'] for r in part))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path,default=PUBLISHED)
    args = parser.parse_args()
    evaluate(args.out,args.weights)
