"""Run two full policies and eight one-decision alternatives on the OEM mesh.

    python -m d1_mac.conditional_replay .mac-cache/conditional --only CV64
    node d1_mac/conditional_replay_frames.cjs .mac-cache/conditional/D1-Conditional.html .mac-cache/frames --film
    ffmpeg -framerate 20 -i .mac-cache/frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Conditional.mp4

Keep rendered files and OEM meshes local. The full trials start at rest. The
short probe starts from a different, frozen Settle trajectory at 4.78 seconds.
Additional names after CV64 must come from the frozen conditional blind report.
"""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .conditional_actions import ARMS, Probe, ROOT
from .conditional_eval import check
from .effect_cases import KEYS, audit
from .grip_conditional import rank_drive, values
from .grip_split_value import BalancedValue, balanced_signatures
from .joint_replay import read
from .p0_replay import assets, archive, compact
from .power_replay import track, terrain
from .settle_replay import capture
from .split_value_samples import (Session, apply_domain, advance, road, branch, ramp,
                                  DT, HORIZON, ARMS as OLD_ARMS)
from .traction_policy import observe

FORK = 239
POSE = ('保留髋膝', '减弱髋膝')
LABELS = ('原轮速修正', '双轴补偿', '偏前轴补偿', '偏后轴补偿')


def historical():
    data = read('stair_split_value/confirmation.json')
    if data['weights']['balanced'] != balanced_signatures():
        raise ValueError('BalancedValue differs from the CV64 comparison')
    case, = [r for r in data['rows'] if r['name'] == 'CV64']
    return case


def controls(g):
    if not g.in_recovery or g.settle_age < 2:
        return {}
    p, w = g.mix
    mode = int(getattr(g, 'mode', w))
    if bool(mode) != bool(w):
        raise ValueError('Contradictory wheel compensation signals')
    selected = dict(pose=int(p), mode=mode, chosen=g.decision is not None)
    if hasattr(g, 'horizons'):
        values = tuple(map(float, g.horizons))
        if len(values) != 3 or not all(-1. <= v <= 1. for v in values):
            raise ValueError('Expected three bounded horizon scores')
        selected.update(horizons=values)
    if hasattr(g, 'blend_weights'):
        weights = tuple(map(float, g.blend_weights))
        if (len(weights) != 3 or not all(0. <= v <= 1. for v in weights)
                or not math.isclose(sum(weights), 1., abs_tol=1.e-7)):
            raise ValueError('Expected three normalized horizon weights')
        predicted = tuple(map(float, g.traction_values))
        if len(predicted) != 2 or not all(-1. <= v <= 1. for v in predicted):
            raise ValueError('Expected two bounded traction scores')
        selected.update(blend=weights, tractionValues=predicted)
    return selected


def traction(p):
    """Wheel-ground tangential force along course +x, excluding normal impacts."""
    output = np.zeros(2)
    wrench = np.empty(6)
    for i, contact in enumerate(p.d.contact):
        if contact.efc_address < 0:
            continue
        a, b = contact.geom
        if b in p.w and p.m.geom_bodyid[a] == 0:
            wheel, sign = b, 1.
        elif a in p.w and p.m.geom_bodyid[b] == 0:
            wheel, sign = a, -1.
        else:
            continue
        mj.mj_contactForce(p.m, p.d, i, wrench)
        # The first local axis is the contact normal. The force is on geom2.
        output[p.w.index(wheel)//2] += sign * (contact.frame[3::3] @ wrench[1:3])
    return output


def meter(sim):
    original = sim.sensors.record
    samples = []

    def record(p, action):
        original(p, action)
        samples.append(traction(p))

    def flush(initial):
        if initial:
            avg = traction(sim.p)
        else:
            if len(samples) != 10:
                raise ValueError('Expected ten 2 ms physics steps per tick')
            avg = np.mean(samples, axis=0)
            samples.clear()
        return dict(frontTraction=float(avg[0]), rearTraction=float(avg[1]))

    sim.sensors.record = record
    return flush


def measure_forces(case, actor, frames, probe=meter):
    """Replay once with a read-only force probe, verifying alignment frame by frame."""
    s = Session('stairs_80')
    apply_domain(s.p, case['domain'])
    s.grip = actor()
    surface = road(case['domain'])
    force = probe(s)
    for i, f in enumerate(frames):
        if i and advance(s, case, i-1, surface) != f['setpoint']:
            raise ValueError('Changed speed command in force replay')
        if s.p.d.qpos[0] != f['x'] or s.p.d.qvel[0] != f['speed']:
            raise ValueError('Force probe did not replicate the original trajectory')
        f.update(force(i == 0))


def compact_frame(f, speed, setpoint, wheels, feedback):
    a, b, c, d = f['force']
    return dict({k: f[k] for k in ('poses', 'x', 'y', 'z', 'pitch', 'roll', 'yaw', 't')},
                frontLoad=a+b, rearLoad=c+d, speed=speed, setpoint=setpoint,
                frontWheel=float(wheels[2]), rearWheel=float(wheels[5]), **feedback)


def full_trial(case, version, actor, parts, probe=meter):
    """Reuse the paired experiment's stage, event, wheel and speed checks."""
    row = json.loads(capture(case, version, actor, controls))
    report = track(row, parts)
    terrain(report['base'])
    frames = []
    for src, f in zip(row['frames'], report['frames'], strict=True):
        selection = {k: src[k] for k in ('pose', 'mode', 'chosen', 'horizons', 'blend', 'tractionValues')
                     if k in src}
        current = compact_frame(f, src['forwardSpeed'], src['setpoint'], src['request'], selection)
        frames.append(dict(current, states=f['stepStates'], impulse=f['upwardNs']))
    info = case[version]
    measure_forces(case, actor, frames, probe)
    return dict(base=report['base'], frames=frames, seconds=report['seconds'],
                result='通过' if info['passed'] else {'stall': '卡阶', 'fallen': '翻倒'}.get(info['state'], '未通过'),
                success=info['passed'], active=info['active_steps'], impulse=info['upward_Ns'],
                rmse=info['speed_rmse_mps'], peak=info['peak_pitch_deg'])


def intervention(case, actor, parts):
    """Branch from Settle, holding its observation history and random domain fixed."""
    s = Session('stairs_80')
    apply_domain(s.p, case['domain'])
    s.grip = Probe()
    surface = road(case['domain'])
    for i in range(FORK):
        advance(s, case, i, surface)
    initial = s.snapshot()
    base = {k: initial[k] for k in ('course', 'profile', 'width', 'goal', 'boxes', 'surfaces') if k in initial}
    saved, = [r for r in read('stair_split_value/examples.json')['rows']
              if r['name'] == case['name'] and r['tick'] == FORK]
    original = dict(zip(OLD_ARMS, saved['arms'], strict=True))
    traces = []
    observations = []

    def monitor(sim):
        samples = []
        force = meter(sim)

        def take():
            f = sim.snapshot()
            if len(f['poses']) != parts or not math.isclose(f['t'], (FORK+len(samples))*DT):
                raise ValueError('Incomplete or misaligned short-window frame')
            f['t'] = DT * len(samples)
            f['force'] = list(map(float, observe(sim.p)[0]))
            cmd = ramp(case, (FORK+len(samples)-1-case['domain']['delay'])*DT)
            samples.append(compact_frame(f, float(sim.p.d.qvel[0]), cmd,
                                         sim.grip.applied_phase, controls(sim.grip)))
            samples[-1].update(force(len(samples) == 1))

        advance_one = sim.step

        def logged(t):
            result = advance_one(t)
            take()
            return result

        take()
        sim.step = logged
        return lambda: dict(frames=samples)

    for arm in ARMS:
        obs, _, result = branch(s, case, FORK, surface, arm, monitor)
        observations.append(obs)
        if arm in original:
            for key, value in result.items():
                if key != 'frames' and not math.isclose(value, original[arm][key], abs_tol=1e-9):
                    raise ValueError(f'CV64 branch {arm} changed {key}')
        if len(result['frames']) != result['ticks']+1 or (not result['failed'] and result['ticks'] != HORIZON):
            raise ValueError('Incomplete short-window trace')
        traces.append(dict(frames=result['frames'], seconds=DT*result['ticks'],
                           label=POSE[arm[0]]+' · '+LABELS[arm[1]],
                           result='失稳' if result['failed'] else '窗口内未失稳',
                           success=not result['failed'], rmse=result['rmse'],
                           distance=result['distance'], peak=math.degrees(result['peak'])))
    if any(v != observations[0] for v in observations[1:]):
        raise ValueError('Initial observations differ')
    if any(t['frames'][0] != traces[0]['frames'][0] for t in traces[1:]):
        raise ValueError('Initial frames differ')
    candidate = actor()
    choice = ARMS.index(tuple(candidate.select(observations[0])))
    prior = ARMS.index(tuple(BalancedValue().choose_channels(observations[0])))
    _, q = values(candidate.forest, observations[0])
    by_pose = [ARMS.index((p, rank_drive(q, p, observations[0], candidate.params)[0]))
               for p in (0, 1)]
    for arm, r in zip(ARMS, traces, strict=True):
        r['value'] = float(q[arm])
    return dict(name='CV64', base=dict(base, roadDomain=case['domain']), tracks=traces,
                start=case['start'], end=case['end'], short=True, focus=.38,
                selection=[prior, choice], byPose=by_pose,
                pair=[ARMS.index((0, 1)), ARMS.index((1, 1))])


def compare(row, actor, parts, previous=BalancedValue,
            labels=('上轮 · 分离估值平衡版', '本轮 · 条件动作价值'), probe=meter):
    case = dict(row, index=row['name'], command=row['start'])
    a = full_trial(case, 'previous', previous, parts, probe)
    b = full_trial(case, 'current', actor, parts, probe)
    if a['base'] != b['base'] or a['frames'][0] != b['frames'][0]:
        raise ValueError('Mismatch in initial conditions')
    if any(x['setpoint'] != y['setpoint'] for x, y in zip(a['frames'], b['frames'])):
        raise ValueError('Unequal command sequences')
    base = a.pop('base')
    b.pop('base')
    a['label'], b['label'] = labels
    # Prefer a transient failure or the first step where lifting outcomes diverge.
    focus = next((r['seconds'] for r in (a, b) if not r['success']), None)
    if focus is None:
        matched = list(zip(a['frames'], b['frames']))
        focus = next((x['t'] for x, y in matched if any(i and j and i != j
                      for i, j in zip(x['states'], y['states']))), None)
        if focus is None:
            focus = max(matched, key=lambda pair: (abs(pair[0]['speed']-pair[1]['speed']),
                        abs(pair[0]['pitch'])))[0]['t']
    return dict(name=case['name'], base=dict(base, roadDomain=case['domain']), tracks=[a, b],
                start=case['start'], end=case['end'], focus=focus, short=False, pair=[0, 1])


def collection(names, actor, parts):
    if not names or len(set(names)) != len(names):
        raise ValueError('Select distinct trial identifiers')
    independent = {}
    if any(n != 'CV64' for n in names):
        from .grip_conditional import signatures
        results = json.loads((ROOT/'blind.json').read_text())
        if results['weights'] != signatures() or results['reference'] != balanced_signatures():
            raise ValueError('Independent evaluation uses other weights')
        check(results['rows'], 'blind')
        independent = {r['name']: r for r in results['rows']}
    cases = []
    for name in names:
        if name == 'CV64':
            old = historical()
            inputs = {k: old[k] for k in KEYS}
            result, events = audit(inputs, actor)
            row = dict(inputs, name=name, previous=old['balanced'], before=old['events']['balanced'],
                       current=result, after=events)
            cases.extend([compare(row, actor, parts), intervention(row, actor, parts)])
        else:
            cases.append(compare(independent[name], actor, parts))
    return cases


def export(cases, source, license_text, out, filename='D1-Conditional.html'):
    template = Path(__file__).with_suffix('.html').read_text()
    data = dict(cases=cases, labels=LABELS, poses=POSE, dt=DT, fork=FORK*DT)
    for token, value in [('__RENDER__', source), ('__THREE_LICENSE__', license_text),
                         ('__TRACES__', archive(compact(data).encode()))]:
        if template.count(token) != 1:
            raise ValueError('Expected exactly one '+token)
        template = template.replace(token, value)
    out.mkdir(parents=True, exist_ok=True)
    (out/filename).write_text(template)
    summary = []
    for c in cases:
        rows = [{k: v for k, v in r.items() if k != 'frames'} for r in c['tracks']]
        summary.append(dict(name=c['name'], short=c['short'], selection=c.get('selection'),
                            byPose=c.get('byPose'), focus=c['focus'], tracks=rows))
        if c.get('multi'):
            summary[-1].update(dataset=c['dataset'], decisions=c['decisions'])
        if c.get('adaptiveWeights') or c.get('chain'):
            summary[-1].update(previousDecisions=c['previousDecisions'])
        if c.get('adaptiveWeights'):
            summary[-1].update(fixedWeights=c['fixedWeights'])
        if c.get('branch'):
            probe=c['branch']
            summary[-1]['branch']=dict(index=probe['index'], action=probe['action'], tick=probe['tick'],
                                        track={k:v for k,v in probe['track'].items() if k!='frames'},
                                        records=probe['records'])
    (out/'replay_metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    from .grip_conditional import Conditional, signatures
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--only', nargs='+', default=['CV64'])
    args = parser.parse_args()
    source, text, count = assets()
    sig = signatures()
    cases = collection(args.only, Conditional, count)
    if sig != signatures():
        raise ValueError('Weights changed while recording')
    export(cases, source, text, args.out)
