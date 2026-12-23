"""Paired D1/elevation replay. Only recorded physics drives the two 3-D models.

    python -m d1_mac.robust_replay OUT --weights PATH [--cases CASES.json]
"""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from d1_gpu_lab.assets import model_ids, WHEEL_RADIUS
from .advance_audit import progress
from .drive_train import DriveAudit
from .mixed import DT, START
from .view3d import geometry, renderer_files
from .visual_model import make_visual_model

STEP_MS = round(DT * 1000)
ARMS = ('after', 'before')
HERE = Path(__file__).parent


class ReplayAudit(DriveAudit):
    """Preserve all-wheel crossings independently of the worst-clearance wheel."""
    def metrics(self, p, term):
        result = super().metrics(p, term)
        for step, detail in zip(self.stairs, self.detail):
            for key, contacts in [('cross_ms', step.cross_ms), ('rear_cross_ms', step.cross_ms[2:])]:
                detail[key] = max(contacts) if None not in contacts else None
        return result


class Exposures:
    """Record missing 10 Hz packets at the controller boundary without resampling."""
    def __init__(self):
        self.dropped_ms = []
        self.count = 0

    def attach(self, driver):
        original = driver.step
        self.decisions = getattr(driver.lift, 'decisions', None)

        def record(tick, body, speed, gravity, depth, base):
            if tick % 5 == 0:
                self.count += 1
                if depth is None:
                    self.dropped_ms.append(tick*STEP_MS)
            return original(tick, body, speed, gravity, depth, base)
        driver.step = record


def cases(path=None):
    """Read local/noise and an optional same-approach clean control."""
    if path is not None:
        specs = json.loads(path.read_text())
    else:
        from .robust_audit import get_case
        specs = {}
        for name, suite, i in [('local', 'grid', 6193), ('noise', 'combined', 6101),
                               ('clean', 'clean', 6101)]:
            row = get_case(suite, i)
            specs[name] = dict(case=i, seed=row['seed'], speed=row['speed'], x=row['start'],
                               scenario=row['scenario'], noise_seed=row['noise_seed'])
    if set(specs) not in ({'local', 'noise'}, {'local', 'noise', 'clean'}):
        raise ValueError('Expected local and noise cases')
    for name, s in specs.items():
        allowed = {'clean'} if name != 'noise' else {'sensor', 'terrain', 'combined'}
        if name=='local' and s['scenario']=='combined':
            if s != dict(specs['noise'],scenario='combined') or specs['noise']['scenario']!='terrain':
                raise ValueError('Combined failure needs a matched terrain control')
            allowed = {'combined'}
        if (s['scenario'] not in allowed or s['seed'] not in (41, 42, 43)
                or not np.isfinite(s['x']) or not 0 < s['speed'] <= 1
                or not isinstance(s['noise_seed'], int) or s['noise_seed'] < 0
                or not isinstance(s['case'], int)):
            raise ValueError(f'Invalid replay specification for {name}')
    if 'clean' in specs:
        for key in ('seed', 'speed', 'x'):
            if specs['noise'][key] != specs['clean'][key]:
                raise ValueError('Noise and clean control must share the same approach')
    return specs


def verify_approach(spec, recordings):
    """A terminated arm may stop early. Never pad it with the other arm's data."""
    for frames in recordings:
        if len(frames) < 2 or not np.isclose(frames[0]['q'][0], spec['x'], atol=1e-8, rtol=0):
            raise ValueError('Replay start does not match the approach')
        brake = START+round(5./spec['speed']/DT)
        for i, f in enumerate(frames[:-1]):
            target = spec['speed'] if START <= i < brake else 0.
            if not np.isclose(f['target'], target, atol=1e-7, rtol=0):
                raise ValueError(f'Command mismatch at tick {i}')


def summarize(row, steps, frames):
    """Audit only. Keep unavailable measurements null even when a leg was lifted."""
    if len(steps) != 4 or not np.isclose(row['x_end'], frames[-1]['q'][0], atol=1.e-8, rtol=0):
        raise ValueError('Unexpected riser count or terminal pose')
    np.testing.assert_allclose(row.pop('xs'), [f['q'][0] for f in frames], atol=1.e-8, rtol=0)
    positions = row.pop('positions')
    if 'start_ms' not in row:  # Detailed traces can supply a different analysis window.
        row.update(progress(positions, steps[1]))
    row['active_crossings'] = sum(int(s['passed'] and s['active']) for s in steps)
    row['uncrossed'] = next((s['step'] for s in steps if not s['passed']), None)
    if row['active_pass'] and (not row['park_pass'] or row['active_crossings'] != len(steps)):
        raise ValueError('Inconsistent active-pass result')
    return dict(result=row, risers=steps, ticks=len(frames))


class Encoder:
    """Use the Drive player's STL mounts, calibrated camera, bracket and screws."""
    def __init__(self):
        self.model = make_visual_model(d435=True)
        self.data = mj.MjData(self.model)
        self.meshes, self.parts, self.ids, self.binary = geometry(self.model)
        self.body = model_ids(self.model)

    def clip(self, frames, profile):
        offset = len(self.binary)
        d = self.data
        quats = np.empty((len(self.ids), 4))
        samples = []
        for tick, frame in enumerate(frames):
            q = np.asarray(frame['q'], dtype=float)
            if (q.shape != (self.model.nq,) or not np.isfinite(q).all()
                    or not np.isclose(np.linalg.norm(q[3:7]), 1.)):
                raise ValueError(f'Invalid pose at tick {tick}')
            d.qpos[:] = q
            mj.mj_fwdPosition(self.model, d)
            for j, geom in enumerate(self.ids):
                mj.mju_mat2Quat(quats[j], d.geom_xmat[geom])
            poses = np.column_stack([d.geom_xpos[self.ids], quats[:, [1, 2, 3, 0]]])
            self.binary.extend(poses.astype('<f4').tobytes())
            wheels = d.geom_xpos[list(self.body.wheel_geoms)]
            ground = np.interp(wheels[:, 0], *zip(*profile))
            gap = (wheels[:, 2]-WHEEL_RADIUS-ground).reshape(2, 2).min(axis=1)
            if not np.allclose(gap, [frame['front'], frame['rear']], atol=1e-5, rtol=0):
                raise ValueError(f'Wheel/terrain mismatch at tick {tick}')
            rot = d.xmat[self.body.base_body]
            pitch = np.degrees(np.arctan2(-rot[6], rot[0]))
            rear = wheels[2:, 0].mean()
            # Match Recorder's strict knee threshold at issue time, before the one-tick motor FIFO.
            front_cmd, rear_cmd = (int(frame['delta'][j] < -.05) for j in (1, 4))
            values = [*q[:3], frame['v'], frame['target'], pitch, rear, *gap,
                      *q[[4, 5, 6, 3]], front_cmd, rear_cmd]
            samples.append([round(float(n), 8) for n in values])
        return dict(pose=offset, rows=samples)

    def write(self, out, report, scenes, filename='D1-Robust.html'):
        meta = dict(dt=DT, meshes=self.meshes, parts=self.parts, wheel_radius=WHEEL_RADIUS,
                    cases=report['cases'], scenes=scenes)
        if 'transfer' in report:
            meta['transfer'] = report['transfer']
        js, license_text = renderer_files()
        text = (HERE/'robust_replay.html').read_text()
        text = (text.replace('__THREE_LICENSE__', license_text.decode())
                .replace('__THREE_MODULE__', base64.b64encode(js).decode())
                .replace('__D1_META__', json.dumps(meta, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c'))
                .replace('__D1_GZIP__', base64.b64encode(gzip.compress(self.binary, 5, mtime=0)).decode()))
        out.mkdir(exist_ok=True, parents=True)
        (out/filename).write_text(text)
        (out/'demo.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
        print(f"{len(self.meshes)} STL · {len(self.parts)} parts · {len(text.encode())/1e6:.2f} MB", flush=True)


def collect(weights, baseline, specs, audit_type=ReplayAudit, analyze=None):
    """Roll out matched approaches and encode only measured frames from each arm."""
    from .robust_env import build_world, run_episode
    encoder = Encoder()
    report = dict(cases=specs, before_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
                  after_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), scenes={})
    scenes = {}
    for name, s in specs.items():
        world = build_world(s['scenario'], s['noise_seed'])
        profile = world.profile
        scene = scenes[name] = dict(profile=profile, clips={})
        records = report['scenes'][name] = dict(profile=profile)
        for arm, path in zip(ARMS, (weights, baseline)):
            sensor = Exposures()
            row, steps, frames = run_episode(path, s['seed'], s['speed'], s['x'], record=True,
                                             audit_type=audit_type, scenario=s['scenario'],
                                             noise_seed=s['noise_seed'], sensor_seed=s.get('sensor_seed'),
                                             configure=sensor.attach)
            if sensor.count != row['camera_frames'] or len(sensor.dropped_ms) != row['dropped_frames']:
                raise ValueError('D435 packet log disagrees with simulator')
            row.update(mode=arm, dropped_ms=sensor.dropped_ms)
            if sensor.decisions is not None:
                row['decisions'] = sensor.decisions
            verify_approach(s, [frames])
            if not np.allclose(world.edges, [(r['edge_m'], sum(t['rise_mm'] for t in steps[:i+1])/1000)
                                             for i, r in enumerate(steps)], atol=1.e-8, rtol=0):
                raise ValueError(f'Terrain mismatch in {name}/{arm}')
            if analyze is not None:
                analyze(row, steps)
            records[arm] = summarize(row, steps, frames)
            if arm == 'before':
                after = records['after']['result']
                limit = min(after['camera_frames'], sensor.count) * 100
                if ([t for t in after['dropped_ms'] if t < limit] !=
                        [t for t in sensor.dropped_ms if t < limit]):
                    raise ValueError('Unpaired D435 packet loss')
            scene['clips'][arm] = encoder.clip(frames, profile) | records[arm]
            print(name, arm, 'passed', row['steps_passed'], 'active crossings', row['active_crossings'],
                  'parked', row['park_pass'], 'window speed', row['traverse_mps'], flush=True)
    return encoder, report, scenes


def demo(out, weights, manifest=None):
    from .robust_env import BASELINE
    encoder, report, scenes = collect(weights, BASELINE, cases(manifest))
    encoder.write(out, report, scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--cases', type=Path)
    args = parser.parse_args()
    demo(args.out, args.weights, args.cases)
