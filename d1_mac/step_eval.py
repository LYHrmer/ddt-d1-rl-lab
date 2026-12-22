"""Paired offline audit. No contact flag or terrain coordinate is sent to the policies."""
from pathlib import Path
from itertools import product
import argparse
import csv
import json
import math

import mujoco as mj
import numpy as np

from .step_env import DT, START, N, BRAKE, EDGE, END, HEIGHT, R, Plant, ZERO, scene
from .step_lift import Controller
from .step_train import frozen


class Audit:
    def __init__(self, p):
        self.terrain = set(p.ids.terrain_geoms)
        self.wheel = {w:j for j,w in enumerate(p.w)}
        self.platform = p.ids.platform_geoms[0] if p.ids.platform_geoms else -1
        self.force = np.empty(6)
        self.bad = False
        self.first = [None]*4
        self.lift = [0.]*4
        self.commanded = [0.]*4
        self.loaded = [None]*4
        self.run = 0
        self.longest = 0
        self.park = []
        self.pitch = 0.
        self.clearance = [None]*4
        self.air = [0]*4
        self.max_air = [0]*4
        self.count = 0

    def record(self, p, action):
        # mj_step retains contacts and geom poses at the beginning of the substep.
        d = p.d
        t = self.count*2
        self.count += 1
        on = [False]*4
        self.pitch = max(self.pitch, abs(p.pitch()))
        for i,c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            a,b = int(c.geom1),int(c.geom2)
            if a in self.terrain:
                a,b = b,a
            if b not in self.terrain or a in self.terrain:
                continue
            if a not in self.wheel:
                self.bad = True
                continue
            j = self.wheel[a]
            if b == self.platform:
                if self.first[j] is None:
                    self.first[j] = t
                if (abs(c.frame[2])>=.7 and abs(c.pos[2]-HEIGHT)<=.010
                        and d.geom_xpos[a,0]>=EDGE):
                    mj.mj_contactForce(p.m,d,i,self.force)
                    if self.force[0]>=1.:
                        on[j] = True
                        if self.loaded[j] is None:
                            self.loaded[j] = t
        self.run = self.run+1 if all(on) else 0
        self.longest = max(self.longest,self.run)
        if self.platform >= 0:
            for j,w in enumerate(p.w):
                x = d.geom_xpos[w,0]
                if x < EDGE-.28:
                    continue
                z = d.geom_xpos[w,2]-R
                if x >= EDGE and self.clearance[j] is None:
                    self.clearance[j] = z-HEIGHT
                if self.first[j] is None and x<EDGE:
                    self.lift[j] = max(self.lift[j],z)
                    self.commanded[j] = max(self.commanded[j], -action[4*j+2])
                    self.air[j] = self.air[j]+1 if z>.010 else 0
                    self.max_air[j] = max(self.max_air[j],self.air[j])
        if p.tick>=BRAKE:
            self.park.append((d.qpos[0],d.qvel[0],d.qvel[1]))

    def metrics(self, p, term):
        clean = not term and not self.bad and not np.any(p.d.warning.number) and p.tick == N
        full = self.platform < 0 or (min(p.d.geom_xpos[p.w,0])>EDGE+.30 and self.longest>=50)
        roll = peak = None
        if len(self.park) == (N-BRAKE)*10:
            x,v,y = np.array(self.park).T
            roll = float(max(np.maximum.accumulate(x)-x)*1000)
            peak = float(np.hypot(v[-250:],y[-250:]).max())
        info = dict(clean=int(clean), term=int(term), nonwheel=int(self.bad),
                    max_pitch_deg=math.degrees(self.pitch),
                    x_end=p.d.qpos[0], rollback_mm=roll, stop_peak=peak,
                    sustained_ms=self.longest*2, complete=int(clean and full),
                    park_pass=int(clean and full and roll<=10. and peak<=.05))
        for name, idx in [('front',slice(0,2)),('rear',slice(2,4))]:
            first, loaded = self.first[idx], self.loaded[idx]
            info[name+'_first_ms'] = min(first) if None not in first else None
            info[name+'_loaded_ms'] = max(loaded) if None not in loaded else None
            info[name+'_pre_mm'] = min(self.lift[idx])*1000
            info[name+'_air_ms'] = 2*min(self.max_air[idx])
            info[name+'_flex_rad'] = min(self.commanded[idx])
            clear = self.clearance[idx]
            info[name+'_edge_mm'] = min(clear)*1000 if None not in clear else None
        # More than 10 mm above level ground for >=20 ms BEFORE contact
        # and flexion command delivered before contact on every leg.
        info['active'] = int(min(self.max_air)>=10 and min(self.commanded)>.05)
        info['active_pass'] = int(info['park_pass'] and info['active'])
        return info


def sample(p, target):
    ws = p.d.geom_xpos[p.w,2].reshape(2,2).mean(axis=1)-R
    return dict(q=p.d.qpos.tolist(),v=float(p.d.qvel[0]),target=target,front=ws[0],rear=ws[1])


def evaluate(p, base, policy, mode, x0, speed, trace=False):
    p.reset(x0)
    c = Controller(p,base,blackout=mode=='blackout')
    audit = Audit(p)
    frames = [sample(p,0.)] if trace else []
    history = []
    term = False
    for i in range(N):
        cmd = speed if START<=i<BRAKE else 0.
        obs = c.observe(cmd)
        if mode in ('flat','p0'):
            action = ZERO
        elif mode=='reference':
            action = c.ref
        else:
            action = c.correction(policy(obs))
            if mode=='no_legs':
                action[[0,1,3,4]] = 0.
        term = p.advance(c.wheel,action,audit)
        if trace:
            frames.append(sample(p,cmd))
        history.append((cmd, p.d.qvel[0], p.v))
        if term:
            break
    row = dict(mode=mode,x0=x0,speed=speed,first_fix_ms=None if c.tracker.first is None else
               c.tracker.first*20,**audit.metrics(p,term))
    row.update(cruise_mae=None, drive_mae=None, estimator_mae=None)
    if p.tick == N:
        cmd, vx, estimate = np.array(history).T
        row.update(cruise_mae=np.mean(np.abs(vx[BRAKE-50:BRAKE]-speed)),
                   drive_mae=np.mean(np.abs(vx[START:BRAKE]-speed)),
                   estimator_mae=np.mean(np.abs(estimate-vx)))
    return row, frames


def run(out, seed, test=False):
    base = frozen(out/'p0.zip')
    policy = frozen(out/'p1.zip')
    initial = frozen(out/'p1_initial.zip')
    plants = [Plant(scene(False)), Plant(scene())]
    rows, clips = [], {}
    starts = [1.15,1.30,1.45] if not test else [1.08,1.21,1.57]
    speeds = [.75,.85,.95,1.05,1.15] if not test else [.80,.90,1.0,1.1]
    modes = ('flat','p0','initial','no_legs','p1','reference','blackout') if not test else ('p0','no_legs','p1')
    for mode in modes:
        group = []
        for x,speed in product(starts,speeds):
            save = x==1.30 and speed==.95 and mode in ('p0','p1','no_legs')
            row,frames = evaluate(plants[int(mode!='flat')],base,
                                  initial if mode=='initial' else policy,mode,x,speed,save)
            if save:
                clips[mode] = frames
            group.append(dict(seed=seed,**row))
        rows.extend(group)
        print(seed,mode,len(group),'clean/complete/park/active/active_pass',
              *[sum(r[k] for r in group) for k in ('clean','complete','park_pass','active','active_pass')],
              'median pre mm', *[round(float(np.median([r[k] for r in group])),1)
                                for k in ('front_pre_mm','rear_pre_mm')],flush=True)
    with (out/('extra.csv' if test else 'audit.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if clips:
        data = dict(dt=DT, edge=EDGE, end=END, height=HEIGHT, speed=.95, seed=seed, x0=1.3, clips=clips)
        (out/'trace.json').write_text(json.dumps(data,allow_nan=False,separators=(',',':')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--extra',action='store_true')
    args = parser.parse_args()
    seed = json.loads((args.out/'p1/train.json').read_text())['seed']
    run(args.out,seed,args.extra)
