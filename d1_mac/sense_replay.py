"""Matched OEM replays with a separate contact-force audit.

    python -m d1_mac.sense_replay .mac-cache/sense --only BL56 CHV26 CHL20 SXV4 SXL8
    node d1_mac/sense_replay_frames.cjs .mac-cache/sense/D1-Sense.html .mac-cache/frames --film
    ffmpeg -framerate 20 -i .mac-cache/frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p D1-Sense.mp4

The default stair pair is BL56 and CHV26. Use SX or SR identifiers for
held-out trajectories. The circuit, jump and slalom are always included. Keep the
self-contained HTML with the OEM meshes local. No force labels enter control.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .blend_replay import GROUPS, evaluated
from .blend_samples import Impulses
from .fusion_audit import _Trace
from .fusion_world import course
from .horizon_samples import Session, DT, SPEC, advance, apply_domain, road
from .p0_replay import assets, archive, compact
from .sense_cases import cases, FOCUS, ROOT
from .traction_policy import observe


def frame(s):
    packet = s.snapshot()
    if s.name == 'stairs_80':
        # The stair audit measures pitch in the travel plane. The generic
        # simulator UI instead uses Euler pitch relative to the current yaw.
        packet['pitch'] = math.degrees(s.p.pitch())
    return dict({k: packet[k] for k in ('t', 'x', 'y', 'z', 'pitch', 'roll', 'yaw', 'poses')},
                vx=float(s.p.d.qvel[0]), actual=observe(s.p)[0])


def environment(s):
    p = s.snapshot()
    return {k: p[k] for k in ('course', 'profile', 'width', 'goal', 'boxes', 'surfaces')
            if k in p}


def record(s, frames, cmd, policy):
    """A force estimate at control tick i belongs to pose i, before integration."""
    current = frames[-1]
    current['command'] = cmd
    if policy == 'sense':
        current['est'] = np.asarray(s.sense.loads, float).tolist()
        current['mode'] = s.sense.mode
    if s.crossing and s.crossing.phase not in ('', 'done'):
        current['phase'] = s.crossing.phase
    frames.append(frame(s))


def validate(frames, parts, policy):
    if len(frames) < 2:
        raise ValueError('Missing rollout')
    for i, f in enumerate(frames):
        if not math.isclose(i*DT, f['t'], abs_tol=1.e-8) or len(f['poses']) != parts:
            raise ValueError('Misaligned time or OEM geometry')
        decision = i < len(frames)-1
        if ('est' in f) != (decision and policy == 'sense'):
            raise ValueError('Force estimate and command are out of sync')
        for key in ('actual', 'est'):
            if key in f and (len(f[key]) != 4 or not all(
                    math.isfinite(x) and x >= 0. for x in f[key])):
                raise ValueError('Invalid wheel forces')


def diagnostics(frames):
    """Control-rate error, without filtering, terminal extension or resampling."""
    count = len(frames)-1
    modes = Counter(f['mode'] for f in frames[:-1])
    delta = np.array([f['est'] for f in frames[:-1]]) - np.array([f['actual'] for f in frames[:-1]])
    diff = np.abs(delta)
    i, j = map(int, np.unravel_index(diff.argmax(), diff.shape))
    return dict(samples=count, modeTicks=dict(modes), maeN=float(diff.mean()),
                wheelMaeN=diff.mean(axis=0).tolist(), rmseN=float(np.sqrt((delta**2).mean())),
                maxErrorN=float(diff[i, j]), maxErrorWheel=j, maxErrorTime=frames[i]['t'])


def track(policy, parts, frames, state, **details):
    validate(frames, parts, policy)
    if policy == 'sense':
        details['audit'] = diagnostics(frames)
    return dict(policy=policy, frames=frames, state=state, seconds=frames[-1]['t'],
                endX=frames[-1]['x'], peakPitchDeg=max(abs(f['pitch']) for f in frames), **details)


def verify_stairs(track_data, ref, forces):
    """Reject a replay if events, timing, trajectory or reintegrated impulses drift."""
    for key, target in [('state', 'state'), ('seconds', 'seconds'), ('endX', 'end_x_m'),
                        ('peakPitchDeg', 'peak_pitch_deg'), ('active', 'active_steps'),
                        ('supportNs', 'upward_Ns'), ('rmse', 'speed_rmse_mps')]:
        a, b = track_data[key], ref[target]
        if not (a == b if isinstance(b, str) else math.isclose(a, b, abs_tol=1.e-8, rel_tol=1.e-9)):
            raise ValueError(f'Replay differs from evaluation in {target}: {a} vs {b}')
    if not np.allclose(track_data['impulsesNs'], forces, rtol=1.e-9, atol=1.e-8):
        raise ValueError('Reintegrated traction impulses differ from evaluation')


def stairs(case, policy, parts):
    s = Session('stairs_80', stair_policy=policy)
    apply_domain(s.p, case['domain'])
    surface = road(case['domain'])
    meter = Impulses(s)
    frames, errors = [frame(s)], []
    for i in range(SPEC['ticks']):
        cmd = advance(s, case, i, surface)
        record(s, frames, cmd, policy)
        f = frames[-1]
        if meter.edges[0][0]-.5 <= f['x'] <= meter.edges[-1][0]+.5:
            errors.append((f['vx']-cmd)**2)
        state = meter.stop(s, i)
        if state:
            break
    trace = track(policy, parts, frames, state, active=meter.active(), supportNs=meter.support(),
                  rmse=math.sqrt(np.mean(errors)) if errors else 1., impulsesNs=meter.forces.j.tolist())
    return environment(s), trace


def jump(policy, parts):
    """Same speed schedule. Only Delta receives scan and jump requests."""
    s = Session('nav_hub', challenge='leap', stair_policy=policy)
    rail, = s.rails
    if not math.isclose(2*rail[0]['hz'], .11):
        raise ValueError('Changed hurdle')
    frames = [frame(s)]
    hit = flight = False
    for i in range(600):
        packet = dict(speed=.41 if i < 20 else .8)
        if policy == 'delta' and s.crossing.phase != 'done':
            packet['skill'] = 'scan' if i < 20 else 'jump'
        s.command(packet, i*DT)
        s.step(i*DT)
        record(s, frames, packet['speed'], policy)
        hit |= bool(s.sensors.wheel_contact or s.sensors.collision)
        flight |= s.crossing.phase == 'tuck' and s.p.d.ncon == 0
        if s.terminal or s.crossing.phase == 'aborted' or frames[-1]['x'] >= 4.8:
            break
    p = s.snapshot()
    ok = flight and s.crossing.phase == 'done' and frames[-1]['x'] >= 4.8 and not hit
    state = 'collision' if hit else 'finish' if ok else s.terminal or 'incomplete'
    return environment(s), track(policy, parts, frames, state, flight=flight, hit=hit,
                                 batteryJ=p['energy']['batteryJ'], peakW=p['energy']['peakW'],
                                 landing=p['landing'], explicitJump=policy == 'delta')


def slalom(policy, parts):
    """Two static obstacles from the native slalom regression, seed 0."""
    s = Session('slalom', layout=0, stair_policy=policy)
    m, d = s.p.m, s.p.d
    moving = [i for i in range(m.ngeom) if m.geom_bodyid[i] and m.geom_contype[i]]
    obstacles = [m.geom(f'barrier_{i}').id for i in range(len(s.world.boxes))]
    frames, hit, gap = [frame(s)], False, None
    for i in range(1500):
        s.command(dict(speed=.60), i*DT)
        s.step(i*DT)
        record(s, frames, .60, policy)
        hit |= bool(s.sensors.collision)
        for obstacle, box in zip(obstacles, s.world.boxes, strict=True):
            if abs(d.qpos[0]-box['x']) < 1.2:
                distance = min(mj.mj_geomDistance(m, d, g, obstacle, 2., None) for g in moving)
                gap = min(gap, distance) if gap is not None else distance
        if s.terminal or d.qpos[0] >= 6.2:
            break
    state = 'collision' if hit else s.terminal or ('finish' if d.qpos[0] >= 6.2 else 'timeout')
    return environment(s), track(policy, parts, frames, state, hit=hit,
                                 minGapMm=None if gap is None else gap*1000,
                                 peakLateralM=max(abs(f['y']) for f in frames))


def circuit(policy, parts):
    """One uninterrupted velocity request. Neither arm receives a skill hint."""
    world = course(28704, rise=.08, hurdle=.11)
    s = Session('fusion_80', world=world, stair_policy=policy)
    observer = _Trace(s, False)
    s.sensors.record = observer.record
    frames = [frame(s)]
    flight = 0
    events = {}
    p = s.p
    for i in range(2500):
        s.command(dict(speed=.80), i*DT)
        s.step(i*DT)
        record(s, frames, .80, policy)
        f = frames[-1]
        if (s.crossing and s.crossing.skill == 'jump' and
                s.crossing.frame is not None and p.d.ncon == 0):
            flight += 20
            events.setdefault('airborne', f['t'])
        # The last wheel must clear a feature, even after a lateral bypass.
        wheels = p.d.geom_xpos[p.w]
        back = (wheels[:, 0]-p.m.geom_size[p.w, 0]).min()
        for key, box in zip(('rail', 'block1', 'block2'), world.boxes, strict=True):
            if back >= box['x']+box['hx'] and not s.sensors.collision:
                events.setdefault(key, f['t'])
        for j, (x, z) in enumerate(world.edges, 1):
            if back >= x and wheels[:, 2].min() > z:
                events.setdefault('step'+str(j), f['t'])
        if s.terminal:
            break
    state = s.terminal or 'timeout'
    if state == 'finish':
        if f['x'] < s.goal or abs(f['y']) > s.width/2-.32:
            state = 'boundary'
        elif 'step4' not in events:
            state = 'incomplete'
    active = sum(min(e.peak_command_air) >= 20 and None not in e.cross_ms for e in observer.stairs)
    return environment(s), track(policy, parts, frames, state, flightMs=flight, active=active,
                                 hit=bool(s.sensors.collision), clearedAtS=events,
                                 stairsCleared=sum(k.startswith('step') for k in events),
                                 blocksCleared=sum(k.startswith('block') for k in events))


def pair(name, dataset, runner, parts, case=None):
    tracks = []
    base = None
    for policy in ('delta', 'sense'):
        world, result = runner(policy, parts)
        if tracks and compact(base) != compact(world):
            raise ValueError('Changed environment between replay arms')
        base = world
        if case is not None:
            key, force = ('current', 'new_force') if tracks else ('previous', 'old_force')
            verify_stairs(result, case[key], case[force])
            if policy == 'sense':
                audit, reference = result['audit'], case['force_error']
                if (audit['modeTicks'] != case['options'] or
                        audit['samples']*4 != reference['samples'] or
                        not math.isclose(audit['maeN'], reference['mae'], abs_tol=1.e-9) or
                        not math.isclose(audit['rmseN'], reference['rmse'], abs_tol=1.e-9)):
                    raise ValueError('Misaligned force estimates or policy modes for '+name)
        tracks.append(result)
    for a, b in zip(*(t['frames'][:-1] for t in tracks)):
        if a['command'] != b['command']:
            raise ValueError('Different command schedules between replay arms')
    row = dict(name=name, dataset=dataset, base=base, tracks=tracks)
    if case is not None:
        row['inputs'] = {k: case[k] for k in ('domain', 'start', 'end', 'onset_s', 'duration_s', 'group')}
    return row


def export(out, rows, renderer, license_text, parts, weights):
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_suffix('.html').read_text()
    for name, value in [('__RENDER__', renderer), ('__THREE_LICENSE__', license_text),
                        ('__TRACES__', archive(compact(rows).encode()))]:
        if template.count(name) != 1:
            raise ValueError('Missing replay token '+name)
        template = template.replace(name, value)
    (out/'D1-Sense.html').write_text(template)
    summary = []
    for row in rows:
        traces = [{k: v for k, v in r.items() if k != 'frames'} for r in row['tracks']]
        summary.append(dict(name=row['name'], dataset=row['dataset'], tracks=traces,
                            inputs=row.get('inputs')))
    report = dict(weights=weights, engine='native', dt=DT, meshes=parts,
                  wheelOrder=['FL', 'FR', 'RL', 'RR'], forceUnits='N',
                  sampling='50 Hz pre-action, terminal frame excluded, unsmoothed',
                  circuit=dict(layout=28704, speed_mps=.80, goal_x_m=16.35,
                               hurdle_m=.11, rise_m=.08, skill_requests=[]),
                  leap=dict(speed_mps=[.41, .8], change_s=.40, goal_x_m=4.8, height_m=.11,
                            delta_requests=['scan', 'jump'], sense_requests=[]),
                  slalom=dict(speed_mps=.60, goal_x_m=6.2, seed=0, obstacles='static'),
                  rows=summary)
    (out/'replay_metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False,
                                                      ensure_ascii=False)+'\n')


def main():
    from .grip_sense import signatures
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--only', nargs='+', default=list(FOCUS), help='Stair cases to compare')
    args = parser.parse_args()
    source, license_text, count = assets()
    sig = signatures()
    rows = [pair('CIRCUIT', '自主性测试', circuit, count)]
    for case, split in evaluated(args.only, sig, cases, ROOT):
        def run(policy, parts):
            return stairs(case, policy, parts)
        rows.append(pair(case['name'], GROUPS[split], run, count, case))
    for name, runner in [('LEAP', jump), ('SLALOM', slalom)]:
        rows.append(pair(name, '联调演示', runner, count))
    if signatures() != sig:
        raise ValueError('Model changed during recording')
    export(args.out, rows, source, license_text, count, sig)


if __name__ == '__main__':
    main()
