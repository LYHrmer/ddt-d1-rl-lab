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
from .pace_metrics import PaceAudit
from .timing import TimingDriver
from .timing_eval import Recorder


def profile():
    return dict(name='D435', resolution=[W,H], K=K.tolist(), fov_deg=fov().tolist(),
                origin_body=T_BODY_CAMERA.tolist(), pitch_deg=PITCH,
                us=US.tolist(), vs=VS.tolist(), hz=10, unit='mm', missing=0)


def trial(world, weights, seed, speed, x, label, trace=False, *, action_log=None):
    driver = TimingDriver(seed, weights, d435=True)
    if action_log is not None:
        driver.lift.action_log = action_log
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


class ReplayPaceAudit(PaceAudit):
    """Retain the 2 ms pre-crossing impulse increments for the offline player."""
    def __init__(self, *args):
        super().__init__(*args)
        self.impulses = {s: {'front':{}, 'rear':{}} for s in self.stairs}

    def pre_contact(self, p, i, step, j):
        before = step.impulse[j]
        super().pre_contact(p,i,step,j)
        # Contact time is the start of the step. Its integral is available at the end.
        ms = 2*self.count
        series = self.impulses[step]['front' if j < 2 else 'rear']
        series[ms] = series.get(ms,0.) + (step.impulse[j]-before)

    def metrics(self, p, term):
        row = super().metrics(p,term)
        records = []
        for step, detail in zip(self.stairs,self.detail):
            record = {}
            for axle, series in self.impulses[step].items():
                np.testing.assert_allclose(sum(series.values()), detail[axle+'_impulse_ns'],
                                           rtol=0., atol=1e-9)
                record[axle] = list(series.items())
            records.append(record)
        row['impulses'] = records
        return row


def demo_cases(fast=False, height=False, clearance=False, pace=False):
    """Preserve the original approach parameters across policy comparisons."""
    if height or clearance or pace:
        # #1710 represents the previous high-speed group's median heights.
        yield 'typical', .7847431527035513, 0., 43, -.08015836202720727
    if fast or height or clearance or pace:
        yield 'fast', .7678785027630806, 0., 42, -.1974735888170014
    if pace:
        return  # Use the exact unshifted stair course from the pace audit.
    yield 'stairs', .60, -.17, 43, .083
    if not (fast or height or clearance):
        yield 'slow', .45, -.17, 43, .083
    yield 'third', .60, .19, 43, .083


def ablation_plan(path):
    """Only anonymous clip slots become filenames. Resolve weights beside the manifest."""
    manifest = json.loads(path.read_text())
    config = {key: manifest[key] for key in ('case','speed','seed','x')}
    if 'train_seed' in manifest:
        config['train_seed'] = manifest['train_seed']
    if not (.0 < config['speed'] <= 1 and np.isfinite(config['x'])):
        raise ValueError('Expected a finite start and valid speed command')
    config['variants'] = []
    arms = [('auto','full',path.parent/manifest['full'])]
    if len(manifest['variants'])!=6:
        raise ValueError('Expected six ablation comparisons')
    for i,variant in enumerate(manifest['variants']):
        key = variant['id']
        if (not key or key in {arm[1] for arm in arms} or not variant['label'].strip()):
            raise ValueError('Each comparison needs a unique id and a label')
        slot = f'v{i+1}'
        config['variants'].append(dict(slot=slot,id=key,label=variant['label']))
        arms.append((slot,key,path.parent/variant['weights']))
    config['sha256'] = {key:digest(w) for _,key,w in arms}
    return config,arms


def smooth_metrics(row):
    """Use audited values, preserving missing data on incomplete timelines."""
    event = dict(max_pitch_deg=row['max_pitch_deg'],
                 speed_std_mps=row['speed_std_mps'] if row['complete'] else None)
    for n in range(1,5):
        key = f'rear{n}_upward_impulse_ns'
        event[key] = row[key]
    return event


def advance_approach():
    """The unchanged failed approach and the exact frozen smooth controller."""
    from .smooth_audit import cases
    folder = Path(__file__).parent/'results/smooth'
    old = folder/'smooth.npz'
    archive = json.loads((folder/'regression/summary.json').read_text())
    if digest(old) != archive['after_sha256']:
        raise ValueError('Smooth weights no longer match historical regression')
    _, speed, offset, seed, x = dict(cases(True))[3353]
    if offset != 0.:
        raise ValueError('Unexpected offset for #3353')
    return old, dict(mid=dict(case=3353, speed=speed, seed=seed, x=x))


def rear_progress(model, frames, flex_ms):
    """Displacement from second rear command application to 180 ms later.

    Frames precede Plant.advance and its single-action FIFO. Reconstruct
    wheel centres at those two poses without reading stale geom_xpos.
    """
    from d1_gpu_lab.assets import model_ids
    from .timing_eval import DELAY_MS
    values = dict(rear2_dx180_mm=None, rear2_wheel_dx180_mm=None)
    if flex_ms is None:
        return values
    period = round(1000*DT)
    start, remainder = divmod(flex_ms + DELAY_MS, period)
    if flex_ms < 0 or remainder or 180 % period:
        raise ValueError('Rear progress must use exact recorded ticks')
    end = start + 180//period
    if end >= len(frames):
        return values
    rear = list(model_ids(model).wheel_geoms)[2:]
    data = mj.MjData(model)

    def position(tick):
        data.qpos[:] = frames[tick]['q']
        mj.mj_fwdPosition(model, data)
        return np.array([data.qpos[0], data.geom_xpos[rear, 0].mean()])

    body, wheels = 1000 * (position(end) - position(start))
    return dict(rear2_dx180_mm=float(body), rear2_wheel_dx180_mm=float(wheels))


def advance_metrics(steps):
    """Report lift and crossing separately, retaining forces up to a stall."""
    event = {}
    for step in steps:
        n = step['step']
        event[f'step{n}_passed'] = step['passed']
        # Episode aggregates omit partial metrics. The per-riser contact
        # integral remains meaningful up to the end of a stalled trajectory.
        event[f'rear{n}_observed_ns'] = step['rear_upward_impulse_ns']
    return event


class BalanceImpulses:
    """Capture measured 2 ms upward impulses before crossing, independently per axle."""

    def __init__(self, *args):
        super().__init__(*args)
        self.axle_impulses = {'front': {}, 'rear': {}}

    def pre_contact(self, p, i, step, j):
        before = self.upward[step][j]
        super().pre_contact(p, i, step, j)
        ms = 2*self.count
        series = self.axle_impulses['front' if j < 2 else 'rear']
        series[ms] = series.get(ms, 0.) + (self.upward[step][j] - before)

    def metrics(self, p, term):
        row = super().metrics(p, term)
        row['axle_impulses'] = {}
        for axle, series in self.axle_impulses.items():
            expected = sum(r[axle+'_upward_impulse_ns'] for r in self.detail)
            np.testing.assert_allclose(sum(series.values()), expected, atol=1.e-9, rtol=0.)
            row['axle_impulses'][axle] = list(series.items())
        return row


def balance_metrics(row):
    """Do not label partial contact records as a four-riser balance measurement."""
    front, rear = row['front_upward_impulse_ns'], row['rear_upward_impulse_ns']
    measured = front is not None and rear is not None
    row['axle_gap_ns'] = abs(front-rear) if measured else None
    row['axle_peak_ns'] = max(front,rear) if measured else None
    return {k:row[k] for k in ('front_upward_impulse_ns', 'rear_upward_impulse_ns',
                               'axle_gap_ns', 'axle_peak_ns', 'speed_span_mps')}


def balance_approaches(specs):
    """Check the matched low and regular mid-speed cases in the released manifest."""
    if set(specs) != {'low','mid'}:
        raise ValueError('Expected one low and one mid-speed balance replay')
    cases = []
    for name, lo, hi in [('low',.45,.55), ('mid',.55,.75)]:
        trial = specs[name]
        if not (isinstance(trial.get('case'),int) and trial.get('seed') in (41,42,43)
                and lo <= trial['speed'] < hi and -.35 <= trial['x'] <= .35):
            raise ValueError(f'Invalid {name} balance replay approach')
        cases.append((name, trial['speed'], 0., trial['seed'], trial['x']))
    return cases


def drive_approaches(specs):
    """Play an exact historical probe first and one representative low-speed pair."""
    low, mid = balance_approaches(specs)
    from .drive_stall import PROBES
    from .drive_audit import cases
    i = specs['mid']['case']
    if i not in (5180,*PROBES):
        raise ValueError('Expected a historical drive probe')
    _,speed,_,seed,x = dict(cases(True))[i]
    if specs['mid'] != dict(case=i,seed=seed,speed=speed,x=x):
        raise ValueError(f'Expected the original approach for #{i}')
    return [mid,low]


class DriveImpulses(BalanceImpulses):
    """Synchronize pre-edge rear support and front braking with the 180 ms window."""

    def __init__(self, *args):
        super().__init__(*args)
        self.rear2_samples = {}
        self.front3_samples = {}

    def pre_contact(self, p, i, step, j):
        before = self.upward[step][j]
        super().pre_contact(p, i, step, j)
        ms = 2*self.count
        if step is self.stairs[1] and j >= 2:
            delta = self.upward[step][j]-before
            self.rear2_samples[ms] = self.rear2_samples.get(ms,0.) + delta
        elif step is self.stairs[2] and j < 2:
            # Same signed world-x convention as advance_diagnose.FrontAudit.
            contact = p.d.contact[i]
            sign = 1. if contact.geom2 == p.w[j] else -1.
            delta = .002 * sign * float(contact.frame[::3] @ self.force[:3])
            self.front3_samples[ms] = self.front3_samples.get(ms,0.) + delta

    def metrics(self, p, term):
        row = super().metrics(p, term)
        np.testing.assert_allclose(sum(self.rear2_samples.values()),
                                   self.detail[1]['rear_upward_impulse_ns'], rtol=0., atol=1.e-9)
        row['drive_impulses'] = dict(rear2=list(self.rear2_samples.items()),
                                     front3=list(self.front3_samples.items()))
        row['front3_jx_ns'] = sum(self.front3_samples.values())
        return row


def demo(out,weights,*,randomized=False,fast=False,height=False,clearance=False,pace=False,
         ablation=None, split=None, smooth=None, advance=False, balance=None, drive=None):
    include_axles = bool(drive or balance)
    manifest = drive or balance or smooth or split
    paired = bool(manifest or advance)
    comparison = 'advance' if advance else 'smooth' if smooth else 'split'
    if include_axles:
        comparison = 'drive' if drive else 'balance'
    baseline = NEW if randomized else OLD
    for enabled, previous in ((fast,'randomized'), (height,'fast'), (clearance,'height')):
        if enabled:
            baseline = Path(__file__).parent/'results'/previous/'timing.npz'
    if ablation or paired:
        pace = True
    if pace:
        from .pace_run import BASE, run_episode
        baseline = BASE
    audit_type = ReplayPaceAudit
    if paired:
        from .split_audit import BASELINE, SupportAudit
        if smooth or advance or include_axles:
            from . import smooth_audit

        class SplitReplayAudit(ReplayPaceAudit, SupportAudit):
            pass

        baseline = smooth_audit.BASELINE if smooth else BASELINE
        if advance:
            baseline, config = advance_approach()
        audit_type = SplitReplayAudit
        if include_axles:
            observer = DriveImpulses if drive else BalanceImpulses

            class AxleReplayAudit(observer, SplitReplayAudit):
                pass

            audit_type = AxleReplayAudit
            previous = 'balance' if drive else 'advance'
            baseline = Path(__file__).parent/'results'/previous/(previous+'.npz')
            if digest(baseline) != json.loads((baseline.parent/'summary.json').read_text())['after_sha256']:
                raise ValueError(f'{previous} weights no longer match the published controller')
    trace = dict(dt=DT,timing=True,camera=profile(),scenes={})
    if ablation:
        config, arms = ablation_plan(ablation)
        trace['ablation'] = config
        stats = dict(ablation=config, scenes={})
        cases = [('typical',config['speed'],0.,config['seed'],config['x'])]
    else:
        stats = dict(after_sha256=digest(weights),before_sha256=digest(baseline),scenes={})
        cases = demo_cases(fast,height,clearance,pace)
        arms = [('auto','after',weights),('wheels','before',baseline)]
        if advance:
            spec = config['mid']
            cases = [('mid',spec['speed'],0.,spec['seed'],spec['x'])]
            trace[comparison] = stats[comparison] = config
        elif include_axles:
            config = json.loads(manifest.read_text())
            cases = drive_approaches(config) if drive else balance_approaches(config)
            trace[comparison] = stats[comparison] = config
        elif manifest:
            config = json.loads(manifest.read_text())
            cases = []
            for key,lo,hi in [('low',.45,.55),('fast',.75,.80)]:
                record = config[key]
                if not (lo <= record['speed'] <= hi and -.35 <= record['x'] <= .35
                        and record['seed'] in (41,42,43)):
                    raise ValueError(f'Invalid {comparison} replay approach')
                cases.append((key,record['speed'],0.,record['seed'],record['x']))
            trace[comparison] = stats[comparison] = config
    for mode, enabled in [('pace',pace), ('clearance',clearance), ('height',height),
                          ('fast',fast), ('randomized',randomized)]:
        if enabled:
            trace[mode] = stats[mode] = True
    decisions = []
    for name,speed,offset,seed,x in cases:
        world = course('stairs',offset=offset,d435=True)
        clips, rear, results, events = {},{},{},{}
        for slot,label,w in arms:
            log = [] if clearance and label=='after' else None
            if pace:
                row,detail,frames = run_episode(w,seed,speed,x,record=True,audit_type=audit_type)
                row['mode'] = label
            else:
                row,detail,frames = trial(world,w,seed,speed,x,label,True,action_log=log)
            if log:
                decisions.extend(dict(scene=name, cmd=speed, **r) for r in log)
            frames16 = images(world,frames)
            np.savez_compressed(out/f'{name}-{slot}-depth.npz',depth_mm=frames16,
                                ticks=np.arange(len(frames16))*5,K=K)
            clips[slot] = frames
            rear[slot] = detail[1]['rear_flex_ms']
            events[slot] = dict(park=row['park_pass'],passed=row['steps_passed'],
                                active=row['steps_active'],rear3_ms=detail[2]['rear_first_ms'])
            # Score from the 500 Hz contact audit, not the 50 Hz render samples.
            if pace:
                events[slot].update(stair_mps=row['stair_mps'], traverse_s=row['traverse_s'],
                                    impulses=row.pop('impulses'))
            if paired:
                events[slot]['upward_ns'] = sum(r[a+'_upward_impulse_ns'] for r in detail
                                                for a in ('front','rear'))
            if ablation or paired:
                events[slot].update(complete=row['complete'],
                                    traverse_mps=row['traverse_mps'] if row['complete'] else None,
                                    rmse=row['traverse_rmse_mps'] if row['complete'] else None)
            if smooth or advance or include_axles:
                smooth_audit.annotate(row,detail)
                events[slot].update(smooth_metrics(row))
                if advance or drive:
                    progress = rear_progress(world.model, frames, rear[slot])
                    row.update(progress)
                    events[slot].update(progress)
                if advance or include_axles:
                    events[slot].update(advance_metrics(detail))
                if include_axles:
                    events[slot]['axle_impulses'] = row.pop('axle_impulses')
                    events[slot].update(balance_metrics(row))
                if drive:
                    from .drive_audit import speed_metrics
                    row.update(speed_metrics(row))
                    events[slot].update(within_5pct=row['within_5pct'],
                                        drive_impulses=row.pop('drive_impulses'),
                                        front3_jx_ns=row['front3_jx_ns'])
            if clearance:
                events[slot]['max_pitch_deg'] = row['max_pitch_deg']
                events[slot]['min_command_air_ms'] = min(
                    r[axle+'_command_air_ms'] for r in detail for axle in ('front','rear'))
            for step, riser in enumerate(detail,1):
                if drive:
                    events[slot][f'rear{step}_precontact_ms'] = riser['rear_precontact_ms']
                if not (pace or ((clearance or height) and step in (2,3))
                        or (fast and step==2) or (randomized and step==3)):
                    continue
                events[slot][f'step{step}_active'] = riser['active']
                events[slot][f'rear{step}_ms'] = riser['rear_first_ms']
                if height or clearance or pace:
                    events[slot][f'rear{step}_flex_ms'] = riser['rear_flex_ms']
                if pace:
                    for field in ('impulse_ns','free','margin_mm'):
                        events[slot][f'rear{step}_{field}'] = riser['rear_'+field]
                if ablation or paired:
                    events[slot][f'front{step}_edge_ms'] = riser['front_edge_ms']
                if clearance or pace:
                    for field in ('edge_mm','edge_ms','support_ms','loaded_ms'):
                        events[slot][f'rear{step}_{field}'] = riser.get('rear_'+field)
                for field in ('active','pre_mm','command_air_ms'):
                    events[slot][f'rear{step}_{field}'] = riser['rear_'+field]
            results[label] = dict(seed=seed,offset=offset,result=row,risers=detail,
                                  exposures=len(frames16),verified_pixels=len(frames16)*len(VS)*len(US))
            print(name,label,row['active_pass'],len(frames16),'exposures',flush=True)
        trace['scenes'][name] = dict(profile=world.profile,clips=clips,rear2_ms=rear,events=events)
        stats['scenes'][name] = results
    if ablation and config['sha256']!={key:digest(w) for _,key,w in arms}:
        raise RuntimeError('Weights changed during replay')
    if decisions:
        write_csv(out/'actions.csv', decisions)
    (out/'demo.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    (out/'trace.json').write_text(json.dumps(trace,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit','demo'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--randomized',action='store_true',
                            help='Compare demo weights against the previous D435 timing policy')
    comparison.add_argument('--fast',action='store_true',
                            help='Compare against the randomized policy on #764 and two regressions')
    comparison.add_argument('--height',action='store_true',
                            help='Compare rear lift on steps 2 and 3 against the fast policy')
    comparison.add_argument('--clearance',action='store_true',
                            help='Compare rear-wheel edge clearance against the height policy')
    comparison.add_argument('--pace',action='store_true',
                            help='Compare speed and pre-crossing wheel contact against the clearance policy')
    comparison.add_argument('--split',type=Path,
                            help='Replay the low and fast split-policy cases against published pace')
    comparison.add_argument('--smooth',type=Path,
                            help='Compare pitch, velocity variation and rear support against split')
    comparison.add_argument('--advance',action='store_true',
                            help='Reproduce historical stall #3353 against the frozen smooth policy')
    comparison.add_argument('--balance',type=Path,
                            help='Compare axle support, speed variation and pitch against advance')
    comparison.add_argument('--drive',type=Path,
                            help='Replay a drive probe and a low-speed pair against balance')
    comparison.add_argument('--ablation',type=Path,
                            help='Replay the full controller and six ablations on one fixed approach')
    parser.add_argument('--jobs',type=int,default=4)
    a = parser.parse_args()
    if any((a.randomized,a.fast,a.height,a.clearance,a.pace,a.split,a.smooth,a.advance,a.balance,a.drive)) and (
            a.mode!='demo' or a.weights is None):
        parser.error('Comparison modes require demo and an explicit --weights file')
    if a.ablation and (a.mode!='demo' or a.weights is not None):
        parser.error('Use demo --ablation MANIFEST without --weights')
    a.out.mkdir(exist_ok=True,parents=True)
    if a.mode=='audit':
        audit(a.out,a.weights or NEW,a.jobs)
    else:
        demo(a.out,a.weights or NEW,randomized=a.randomized,fast=a.fast,height=a.height,
             clearance=a.clearance,pace=a.pace,ablation=a.ablation,split=a.split,smooth=a.smooth,
             advance=a.advance,balance=a.balance,drive=a.drive)
