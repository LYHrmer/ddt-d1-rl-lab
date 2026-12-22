"""Evaluate paired deterministic BasicEnv policies with true motion for scoring only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .basic import BasicEnv, KINDS, RIGHT, START, STOP, END, load


def trial(env, options, mode, predict):
    obs, _ = env.reset(options=options)
    p = env.p
    xs, velocities, pitch, errors = [], [], [], []
    for tick in range(END):
        if mode=='blind':
            obs[8:] = 0.
        action = [0.] if mode=='feedforward' else predict(obs)
        obs,_,fail,_,info = env.step(action)
        if START<=tick<STOP:
            errors.append(info['error'])
        if tick>=STOP:
            xs.append(p.d.qpos[0])
            velocities.append(np.hypot(*p.d.qvel[:2]))
        pitch.append(abs(p.pitch()))
        if fail:
            break
    clean = not fail and not np.any(p.d.warning.number) and p.tick==END
    rear = float(np.min(p.d.geom_xpos[p.w,0]))
    over = clean and rear>RIGHT+.10
    rollback = float(np.max(np.maximum.accumulate(xs)-xs)) if xs else None
    peak = float(max(velocities[-25:])) if velocities else None
    park = over and rollback<=.010 and peak<=.05
    return dict(kind=env.kind,mode=mode,**options,clean=int(clean),passed=int(over),
                parked=int(park),elapsed_ticks=p.tick,mae_m_s=float(np.mean(errors)) if errors else None,
                rear_x_m=rear,pitch_peak_deg=float(np.rad2deg(max(pitch))),
                rollback_m=rollback,stop_peak_m_s=peak)


def evaluate(out, dest):
    predict = load(out/'basic.npz')
    initial = load(out/'initial.npz')
    rows = []
    summary = {}
    for kind in KINDS:
        env = BasicEnv(kind)
        summary[kind] = {}
        modes = ('ppo','blind','feedforward','initial')
        for speed in (.45,.60,.70,.85):
            for i,(x,grade) in enumerate(((-.08,3.5),(.05,4.),(.15,4.5))):
                options = dict(speed=speed,x=x,layout=100+i if kind=='rough' else 0,
                               grade=grade if kind in ('up','down') else 0.)
                for mode in modes:
                    rows.append(trial(env,options,mode,initial if mode=='initial' else predict))
        for mode in modes:
            part = [r for r in rows if r['kind']==kind and r['mode']==mode]
            summary[kind][mode] = {
                key:sum(r[key] for r in part) for key in ('clean','passed','parked')}
            summary[kind][mode].update(n=len(part),mae_m_s=round(float(np.mean([r['mae_m_s'] for r in part])),6))
        print(kind,summary[kind],flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'audit.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if out.resolve()!=dest.resolve():
        for name in ('training.json','basic.npz','initial.npz'):
            (dest/name).write_bytes((out/name).read_bytes())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--dest',type=Path)
    args = parser.parse_args()
    evaluate(args.out,args.dest or args.out)
