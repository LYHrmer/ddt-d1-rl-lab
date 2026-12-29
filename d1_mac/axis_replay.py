"""Offline synchronized D1 replays. Run after sealing the evaluation results.

    python -m d1_mac.axis_replay /path/to/local/outputs
    node d1_mac/axis_replay_frames.cjs /path/to/local/outputs/D1-Axis.html /tmp/frames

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
from .env import Q0
from .fetch_meshes import MESHES
from .d435_visual import DIGESTS

DT = .02
STAGES = ('cruise', 'load', 'push', 'tuck', 'extend', 'recover', 'brake')


def stage(phase, braking):
    if braking:
        return 'brake'
    for end, label in zip((0, 13, 19, 31, 35), STAGES):
        if phase < end:
            return label
    return 'recover'


def pitch(flat):
    return math.degrees(math.atan2(-flat[6], math.hypot(flat[0], flat[3])))


def pair_mean(values):
    return np.asarray(values).reshape(2, 2).mean(axis=1).tolist()


def body(s, ids, rails, t):
    """Read current estimator output and renderer telemetry, without stepping."""
    p, est = s.p, s.est
    data = p.d
    rotation = data.xmat[p.b]
    yaw = math.atan2(rotation[3], rotation[0])
    quats = np.empty((len(ids), 4))
    for j, geom in enumerate(ids):
        mj.mju_mat2Quat(quats[j], data.geom_xmat[geom])
    poses = np.column_stack([data.geom_xpos[ids], quats[:, [1, 2, 3, 0]]])
    x, y, z = map(float, data.qpos[:3])
    vx, vy = data.qvel[:2]
    return dict(t=round(t, 3), x=x, y=y, z=z, yaw=math.degrees(yaw),
                pitch=pitch(rotation), roll=math.degrees(math.atan2(rotation[7], rotation[8])),
                speed=float(vx * math.cos(yaw) + vy * math.sin(yaw)),
                estSpeed=float(est.speed), estPitch=pitch(np.ravel(est.rot)),
                estX=float(est.travel[0]), estY=float(est.travel[1]),
                knees=pair_mean(est.q[2::4]), poses=poses.round(7).tolist(),
                railX=data.geom_xpos[rails, 0].tolist())


def command(p, actor):
    """Capture a decision before the FIFO delay, including the actuator limits."""
    target = p.io.last_clipped * p.scale
    state = [stage(v, actor.braking) for v in actor.axles]
    return dict(stages=state, phases=list(map(float, actor.axles)),
                mode='brake' if actor.braking else actor.stage,
                rates=pair_mean(target[3::4]), targets=pair_mean((Q0 + target)[2::4]))


def audit(frames):
    def rms(key, estimate):
        return float(np.sqrt(np.mean([(f[key] - f[estimate])**2 for f in frames])))
    commands = frames[:-1]
    different = sum(f['stages'][0] != f['stages'][1] for f in commands)
    return dict(frames=len(frames), speedRmse=rms('speed', 'estSpeed'),
                pitchRmseDeg=rms('pitch', 'estPitch'), xRmse=rms('x', 'estX'),
                yRmse=rms('y', 'estY'), differentStageTicks=different,
                phaseGap=max(abs(f['phases'][0] - f['phases'][1]) for f in commands),
                brakeStart=next((f['t'] for f in commands if f['mode']=='brake'), None))


def make(job):
    parts, (split, record, ref) = job
    scene, tracks, env = record['scene'], [], None
    for policy in (ref, 'axis'):
        frames, rail_ids = [], []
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
            else:
                # The completed integration interval reveals the decision at its start.
                frames[-1].update(command(p, actor))
            t = len(frames) * DT
            if abs(p.d.time - start - t) > 1.e-8:
                raise ValueError('Control clock drift')
            frames.append(body(s, ids, rail_ids, t))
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
        if saved['brake'] and not math.isclose(report['brakeStart'], saved['brake']['t'], abs_tol=1.e-8):
            raise ValueError('Brake command misaligned')
        if any(abs(frames[-1][key] - saved['end'][key]) > 1.e-8 for key in ('x', 'y')):
            raise ValueError('Terminal pose mismatch')
        tracks.append(dict(policy=policy, frames=frames, seconds=frames[-1]['t'],
                           audit=report, **saved))

    left, right = (track['frames'] for track in tracks)
    if left[0]['poses'] != right[0]['poses'] or any(a['railX'] != b['railX'] for a,b in zip(left,right)):
        raise ValueError('Start or moving obstacle mismatch')
    moving = np.ptp([f['railX'] for f in left + right], axis=0).max() > 0.
    return dict(scene=scene, name=scene['name'], base=env, tracks=tracks, moving=bool(moving),
                dataset={'test':'独立测试', 'stress':'加压测试', 'brake':'制动验证', 'dev':'开发集'}[split])


def simulate(scene, mode, trace):
    from .axis_eval import simulate as evaluate
    return evaluate(scene, mode, trace)


def choose(rows):
    """Illustrative outcomes selected after the evaluation. Never used for scoring."""
    picked, used = [], set()
    def pick(predicate, ref='flux'):
        for split, record in rows:
            scene, runs = record['scene'], record['runs']
            if scene['name'] in used or ref not in runs:
                continue
            if predicate(runs['axis'], runs[ref], scene, split):
                picked.append((split, record, ref))
                used.add(scene['name'])
                return True
        return False

    if not pick(lambda a,b,r,s: a['fast'] and not b['fast'] and r.get('motions')
                                 and any(e.get('maxSplit',0)>.1 for e in a['actions'])):
        if not pick(lambda a,b,r,s: a['fast'] and not b['fast']):
            pick(lambda a,b,r,s: a['fast'] and r.get('motions'))
    if not pick(lambda a,b,r,s: a['fast'] and b['fast'] and len(r['sequence']) > 1 and s=='stress'):
        pick(lambda a,b,r,s: a['fast'] and b['fast'] and len(r['sequence']) > 1)
    if not pick(lambda a,b,r,s: a['brake'] and a['brake']['safe'] and b['brake'] and not b['brake']['safe'], 'zero'):
        pick(lambda a,b,r,s: a['brake'] and a['brake']['safe'], 'zero')
    pick(lambda a,b,r,s: a['brake'] and not a['brake']['safe'], 'zero')
    pick(lambda a,b,r,s: not a['fast'] and b['fast'])
    pick(lambda a,b,r,s: a['state']=='collision')
    pick(lambda a,b,r,s: a['brake'] and s != 'brake')
    for ref in ('rule','clock','shared'):
        pick(lambda a,b,r,s: a['fast'] != b['fast'], ref)
    if not picked:
        raise ValueError('No matched scenes')
    return picked


def write(out, records, bundle, lock):
    source, license_text, parts = bundle
    s = Path(__file__).with_suffix('.html').read_text()
    for token, value in [('__THREE_LICENSE__',license_text), ('__RENDER__',source),
                         ('__TRACES__',archive(compact(records).encode()))]:
        if s.count(token) != 1:
            raise ValueError('Replay template changed at ' + token)
        s = s.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    (out/'D1-Axis.html').write_text(s)
    metrics = dict(lock=lock, dt=DT, meshes=parts, vendorMounts=22,
                   vendorSha256={k:v[1] for k,v in MESHES.items()}, cameraSha256=DIGESTS,
                   htmlSha256=sha256(s.encode()).hexdigest(), rows=[dict(scene=r['scene'], dataset=r['dataset'],
        tracks=[{k:v for k,v in t.items() if k!='frames'} for t in r['tracks']]) for r in records])
    (out/'D1-Axis-metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    print('verified',len(records),flush=True)


def main(out):
    from .axis_eval import digest, read
    lock = read('lock')
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed')
    rows = []
    for split in ('test', 'stress', 'brake'):
        result = read(split)
        if result['lock'] != lock:
            raise ValueError('Inconsistent evaluation inputs')
        rows.extend((split,g) for g in result['rows'])
    selected = choose(rows)
    if not any(g['runs']['axis']['fast'] for _, g, _ in selected):
        raise ValueError('No successful Axis reference')
    if not any(g['runs']['axis']['brake'] for _, g, _ in selected):
        raise ValueError('No actual braking demonstration')
    if not any(not g['runs']['axis']['fast'] and split != 'brake' for split, g, _ in selected):
        if any(not g['runs']['axis']['fast'] and split != 'brake' for split, g in rows):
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
