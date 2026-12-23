"""Paired D435 runs. Freeze one actor before evaluating published and fresh stairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .d435 import K, W, H, PITCH, OLD, NEW, Depth, fov
from .mixed import START, DT, US, VS, T_BODY_CAMERA, course, episode
from .mixed_eval import write_csv
from .timing import TimingDriver
from .timing_eval import Recorder


def profile():
    return dict(name='D435', resolution=[W,H], K=K.tolist(), fov_deg=fov().tolist(),
                origin_body=T_BODY_CAMERA.tolist(), pitch_deg=PITCH,
                us=US.tolist(), vs=VS.tolist(), hz=10, unit='mm', missing=0)


def trial(world, weights, seed, speed, x, label, trace=False):
    driver = TimingDriver(seed, weights, d435=True)
    controller = Recorder(driver,label)
    row, detail, frames = episode(world,controller,speed,START+round(5./speed/DT),x,trace)
    controller.annotate(row,detail)
    return row,detail,frames


def tests():
    for speed in (.45,.5,.6,.7,.8):
        for offset in (-.17,0.,.19):
            for seed,x in ((41,-.073),(42,0.),(43,.083)):
                yield 'published',speed,offset,seed,x
    rng = np.random.default_rng(43507)
    for i in range(18):
        yield ('random', float(rng.uniform(.45,.8)), float(rng.uniform(-.19,.2)),
               41+i%3, float(rng.uniform(-.11,.11)))


def paired(job):
    (split,speed,offset,seed,x),weights = job
    world = course('stairs',offset=offset,d435=True)
    records,risers = [],[]
    for label,w in [('before',OLD),('after',weights)]:
        row,detail,_ = trial(world,w,seed,speed,x,label)
        case = dict(split=split,offset=offset,seed=seed,speed=speed,start=x,mode=label)
        records.append({**case,**row})
        risers.extend({**case,**r} for r in detail)
    return records,risers


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(out,weights,jobs):
    records,risers = [],[]
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for rows,steps in workers.map(paired,[(case,weights) for case in tests()]):
            records.extend(rows)
            risers.extend(steps)
    write_csv(out/'pairs.csv',records)
    write_csv(out/'risers.csv',risers)
    stats = dict(camera=profile(),before_sha256=digest(OLD),after_sha256=digest(weights),
                 seed=43507,mujoco=mj.__version__,numpy=np.__version__)
    for split in ('published','random'):
        stats[split] = {}
        for label in ('before','after'):
            subset = [r for r in records if r['split']==split and r['mode']==label]
            stats[split][label] = dict(trials=len(subset),
                **{k:sum(r[k] for r in subset) for k in ('complete','park_pass','active_pass','nonwheel')},
                all_four=sum(r['steps_passed']==4 for r in subset),
                past_second=sum(r['steps_passed']>=2 for r in subset))
        print(split,stats[split])
    (out/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


def images(world,frames):
    """Recast from the 50 Hz poses at each actual exposure. No future positions."""
    model = world.model
    data = mj.MjData(model)
    depth = Depth(full=True)
    captures = []
    for tick,frame in enumerate(frames):
        if tick==len(frames)-1:
            break  # Final pose after the last decision has no new observation.
        if ('z_mm' in frame) != (tick%5==0):
            raise ValueError(f'Unexpected exposure at tick {tick}')
        if 'z_mm' in frame:
            data.qpos[:] = frame['q']
            mj.mj_forward(model,data)
            image = depth.read(model,data)
            np.testing.assert_array_equal(image[np.ix_(VS,US)],frame['z_mm'],
                                          err_msg=f'Control and replay disagree at tick {tick}')
            captures.append(image)
    return np.stack(captures)


def demo(out,weights,*,randomized=False):
    baseline = NEW if randomized else OLD
    stats = dict(after_sha256=digest(weights),before_sha256=digest(baseline),scenes={})
    trace = dict(dt=DT,timing=True,camera=profile(),scenes={})
    if randomized:
        trace['randomized'] = stats['randomized'] = True
    for name,speed,offset in [('stairs',.60,-.17),('slow',.45,-.17),('third',.60,.19)]:
        world = course('stairs',offset=offset,d435=True)
        clips, rear, results, events = {},{},{},{}
        for slot,label,w in [('auto','after',weights),('wheels','before',baseline)]:
            row,detail,frames = trial(world,w,43,speed,.083,label,True)
            frames16 = images(world,frames)
            np.savez_compressed(out/f'{name}-{slot}-depth.npz',depth_mm=frames16,
                                ticks=np.arange(len(frames16))*5,K=K)
            clips[slot] = frames
            rear[slot] = detail[1]['rear_flex_ms']
            events[slot] = dict(park=row['park_pass'],passed=row['steps_passed'],
                                active=row['steps_active'],rear3_ms=detail[2]['rear_first_ms'])
            if randomized:
                # Score from the 500 Hz contact audit, not the 50 Hz render samples.
                third = detail[2]
                events[slot].update(step3_active=third['active'],rear3_active=third['rear_active'],
                                    rear3_pre_mm=third['rear_pre_mm'],
                                    rear3_command_air_ms=third['rear_command_air_ms'])
            results[label] = dict(seed=43,offset=offset,result=row,risers=detail,
                                  exposures=len(frames16),verified_pixels=len(frames16)*len(VS)*len(US))
            print(name,label,row['active_pass'],len(frames16),'exposures',flush=True)
        trace['scenes'][name] = dict(profile=world.profile,clips=clips,rear2_ms=rear,events=events)
        stats['scenes'][name] = results
    (out/'demo.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    (out/'trace.json').write_text(json.dumps(trace,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit','demo'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--randomized',action='store_true',
                        help='Compare demo weights against the previous D435 timing policy')
    parser.add_argument('--jobs',type=int,default=4)
    a = parser.parse_args()
    if a.randomized and (a.mode!='demo' or a.weights is None):
        parser.error('--randomized requires demo and an explicit --weights file')
    a.out.mkdir(exist_ok=True,parents=True)
    if a.mode=='audit':
        audit(a.out,a.weights or NEW,a.jobs)
    else:
        demo(a.out,a.weights or NEW,randomized=a.randomized)
