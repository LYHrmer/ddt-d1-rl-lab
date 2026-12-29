"""Offline synchronized D1 replays. Run after sealing the evaluation results.

    python -m d1_mac.keel_replay /path/to/local/outputs
    node d1_mac/keel_replay_frames.cjs /path/to/local/outputs/D1-Keel.html /tmp/frames

The replay observer is write-only from the simulation's perspective. Geometry,
pose and true motion are display data. Every exported episode is replayed and
checked against its saved result before embedding any vendor assets.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from .p0_replay import archive, assets, compact
from .fetch_meshes import MESHES
from .d435_visual import DIGESTS
from .axis_replay import DT, audit, body, command


def visual_gap(p, bars, robot):
    """Offline diagnostic only. Shortest separation at this 50 Hz pose."""
    return min(mj.mj_geomDistance(p.m, p.d, i, j, 8., None) for i in robot for j in bars)


def decisions(p, actor):
    record = command(p, actor)
    for key in ('bound', 'closing'):
        value = getattr(actor, key, None)
        record[key] = None if value is None else float(value)
    return record


def make(job):
    parts, (split, record, ref) = job
    scene, tracks, env = record['scene'], [], None
    for policy in (ref, 'keel'):
        frames, rail_ids, robot = [], [], []
        ids = start = None

        def capture(s, actor, first):
            nonlocal env, ids, start
            p, model = s.p, s.p.m
            if first:
                start = p.d.time
                snapshot = s.snapshot()
                current = {k: snapshot[k] for k in ('course','profile','width','goal','boxes','surfaces')}
                if env is not None and env != current:
                    raise ValueError('Environment mismatch')
                env = current
                ids = np.flatnonzero((model.geom_group == 2) &
                                     (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
                mounted = [model.body(model.geom_bodyid[i]).name for i in ids]
                vendor = [i for i, name in zip(ids, mounted) if not name.startswith('d435')]
                if len(vendor) != 22 or len(set(model.geom_dataid[vendor])) != 11:
                    raise ValueError('Missing D1 manufacturer mesh or mount')
                if len(ids) != parts or any(b['kind'] != 'hurdle' for b in current['boxes']):
                    raise ValueError('Missing OEM parts or unexpected obstacle type')
                rail_ids.extend(model.geom('barrier_' + str(i)).id for i in range(len(current['boxes'])))
                # Use only physical, collision-enabled D1 geoms. The D435
                # remains part of the rigid assembly. Visual meshes are excluded.
                bar = rail_ids[0]
                robot.extend(i for i in range(model.ngeom)
                             if model.body_rootid[model.geom_bodyid[i]] == p.b and
                             (model.geom_contype[i] & model.geom_conaffinity[bar]
                              or model.geom_conaffinity[i] & model.geom_contype[bar]))
                if not set(p.w).issubset(robot):
                    raise ValueError('Incomplete clearance geometry')
            else:
                # The completed integration interval reveals the decision at its start.
                frames[-1].update(decisions(p, actor))
            t = len(frames) * DT
            if abs(p.d.time - start - t) > 1.e-8:
                raise ValueError('Control clock drift')
            frames.append(body(s, ids, rail_ids, t))
            frames[-1]['gap'] = visual_gap(p, rail_ids, robot)
            if first and frames[-1]['poses'] != snapshot['poses']:
                raise ValueError('Compiled visual pose order differs from the D1 asset assembly')

        outcome = simulate(scene, policy, capture)
        saved = record['runs'][policy]
        if abs(outcome['end']['joules'] - saved['end']['joules']) >= 1.e-7:
            raise ValueError('Energy mismatch')
        outcome['end']['joules'] = saved['end']['joules']
        if (json.loads(compact(outcome)) != saved or
                not math.isclose(frames[-1]['t'], saved['end']['t'], abs_tol=1.e-8)):
            raise ValueError(f"Replay drift for {scene['name']} / {policy}")
        report = audit(frames)
        if saved['brake']:
            j = round(saved['brake']['t'] / DT)
            issue = frames[j]
            report['stop'] = dict(gapAtDecision=issue['gap'], bound=issue['bound'],
                                  closing=issue['closing'],
                                  minGap50Hz=min(f['gap'] for f in frames[j:]))
            if (saved['brake']['safe'] and
                    (saved['state'] != 'veto' or saved['brake']['rest'] < .4 or
                     len(frames)-1-j < 100 or saved['contacts'])):
                raise ValueError('Incomplete stop in successful brake replay')
        if saved['brake'] and not math.isclose(report['brakeStart'], saved['brake']['t'], abs_tol=1.e-8):
            raise ValueError('Brake command misaligned')
        if any(abs(frames[-1][key] - saved['end'][key]) > 1.e-8 for key in ('x', 'y')):
            raise ValueError('Terminal pose mismatch')
        tracks.append(dict(policy=policy, stopTrial=split in ('brake','old_brake'), frames=frames, seconds=frames[-1]['t'],
                           audit=report, **saved))

    left, right = (track['frames'] for track in tracks)
    if left[0]['poses'] != right[0]['poses'] or any(a['railX'] != b['railX'] for a,b in zip(left,right)):
        raise ValueError('Start or moving obstacle mismatch')
    moving = np.ptp([f['railX'] for f in left + right], axis=0).max() > 0.
    return dict(scene=scene, name=scene['name'], base=env, tracks=tracks, moving=bool(moving),
                split=split, stopping=split in ('brake','old_brake'),
                dataset={'test':'独立测试', 'stress':'加压测试', 'brake':'独立制动测试',
                         'old_brake':'历史制动回归', 'dev':'开发集'}[split])


def simulate(scene, mode, trace):
    from .keel_eval import simulate as evaluate
    return evaluate(scene, mode, trace)


def choose(rows):
    """Sample paired outcomes after evaluation, never for policy selection."""
    picked, used = [], set()

    def pick(ref, predicate, eligible=('test', 'stress'), data=None):
        for split, record in (rows if data is None else data):
            scene, runs = record['scene'], record['runs']
            if split not in eligible or scene['name'] in used or ref not in runs:
                continue
            if predicate(runs['keel'], runs[ref], scene):
                picked.append((split, record, ref))
                used.add(scene['name'])
                return True
        return False

    def safe(r):
        return bool(r['brake'] and r['brake']['safe'])

    def win(a,b,r):
        return a['fast'] and not b['fast']

    def loss(a,b,r):
        return b['fast'] and not a['fast']

    # Include a paired win and loss when available. Show at least one
    # common completion for the energy comparison.
    if not pick('flux', lambda a,b,r: win(a,b,r) and r.get('motions')):
        pick('flux', win)
    if not pick('flux', lambda a,b,r: a['fast'] and b['fast'] and len(r['sequence']) > 1, ('stress',)):
        pick('flux', lambda a,b,r: a['fast'] and b['fast'] and len(r['sequence']) > 1)
    if not pick('rule', win):
        pick('rule', lambda a,b,r: a['fast'] and b['fast'])
    pick('rule', loss)
    pick('flux', loss)
    pick('flux', lambda a,b,r: a['state']=='collision')
    pick('flux', lambda a,b,r: not a['fast'] and a['brake'])
    if not any(not g['runs']['keel']['fast'] for _,g,_ in picked):
        pick('flux', lambda a,b,r: not a['fast'])

    pick('shared', lambda a,b,r: a['fast'] != b['fast'])

    stop = ('brake',)
    if not pick('axis', lambda a,b,r: safe(a) and not safe(b), stop):
        pick('axis', lambda a,b,r: safe(a), stop)
    if not pick('axis', lambda a,b,r: not safe(a) and safe(b), stop):
        pick('axis', lambda a,b,r: not safe(a), stop)

    pick('late_brake', lambda a,b,r: safe(a) and not safe(b), stop)

    # Distinguish a late physical impact after rest from an impact in motion.
    old = [(s,r) for s,r in rows if s=='old_brake' and r['runs']['axis']['state']=='collision']
    past = sorted(old, key=lambda x:x[1]['runs']['axis']['brake']['rest'])
    for order in (past[::-1], past):
        if not pick('axis', lambda a,b,r: safe(a), ('old_brake',), order):
            pick('axis', lambda a,b,r: True, ('old_brake',), order)
    if not picked:
        raise ValueError('No matched scenes')
    return picked


def write(out, records, bundle, lock):
    source, license_text, parts = bundle
    # The stopping scenes need more room in front of the D1 without
    # shrinking the airborne pose on the regular courses.
    before = 'const look=nav?(side?.08:.38)'
    if source.count(before) != 1:
        raise ValueError('Review camera framing after driver change')
    source = source.replace(before, 'const look=nav?(side?(r.stopView?.54:.08):.38)')
    s = Path(__file__).with_suffix('.html').read_text()
    for token, value in [('__THREE_LICENSE__',license_text), ('__RENDER__',source),
                         ('__TRACES__',archive(compact(records).encode()))]:
        if s.count(token) != 1:
            raise ValueError('Replay template changed at ' + token)
        s = s.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    (out/'D1-Keel.html').write_text(s)
    metrics = dict(lock=lock, dt=DT, meshes=parts, vendorMounts=22,
                   vendorSha256={k:v[1] for k,v in MESHES.items()}, cameraSha256=DIGESTS,
                   htmlSha256=sha256(s.encode()).hexdigest(), rows=[dict(scene=r['scene'], dataset=r['dataset'],split=r['split'],
        tracks=[{k:v for k,v in t.items() if k!='frames'} for t in r['tracks']]) for r in records])
    (out/'D1-Keel-metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    print('verified',len(records),flush=True)


def main(out):
    from .keel_eval import digest, read
    lock = read('lock')
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed')
    rows = []
    for split in ('test', 'stress', 'brake', 'old_brake'):
        result = read(split)
        if result['lock'] != lock:
            raise ValueError('Inconsistent evaluation inputs')
        rows.extend((split,g) for g in result['rows'])
    selected = choose(rows)
    if not any(g['runs']['keel']['fast'] for _, g, _ in selected):
        raise ValueError('No successful Keel reference')
    if not any(g['runs']['keel']['brake'] for _, g, _ in selected):
        raise ValueError('No actual braking demonstration')
    if not any(s=='old_brake' for s, _, _ in selected):
        raise ValueError('No prior braking collision represented')
    if not any(not g['runs']['keel']['fast'] and split in ('test','stress') for split, g, _ in selected):
        if any(not g['runs']['keel']['fast'] and split in ('test','stress') for split, g in rows):
            raise ValueError('Independent failures must be represented')
    print([(g['scene']['name'],ref) for _,g,ref in selected], flush=True)
    bundle = assets()
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(make, [(bundle[2], item) for item in selected]))
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed during replay')
    write(out, records, bundle, lock)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
