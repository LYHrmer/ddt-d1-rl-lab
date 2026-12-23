"""Offline D1 depth, elevation and action replay for the archived approach #5180.

    python -m d1_mac.elevation_view OUT --weights PATH

Only the live policy builds the map. The second, full-resolution ray cast and
wheel markers are for display after the rollout, never inputs to the policy.
"""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from d1_gpu_lab.assets import model_ids
from .d435 import Depth, W, H, VS, K
from .elevation import U, X, Y, DX, DY, SHAPE, project
from .elevation_policy import COLUMNS, PATCH, LIMIT
from .mixed import course, episode, START, DT
from .pace_metrics import PaceAudit
from .timing import TimingDriver
from .timing_eval import Recorder
from task_a.tools.d1g2_taska_depth import level_axes

HERE = Path(__file__).parent
STEP_MS = round(DT * 1000)
INTERVAL = 5
DELAY = 2


def source_tick(tick):
    """Most recent exposure delivered to the estimator, including its latency."""
    return None if tick < DELAY else (tick-DELAY)//INTERVAL*INTERVAL


def grid_packet(grid, tick):
    """Store signed millimetres, per-mille confidence and age in ms, x-major."""
    height, confidence, age = grid
    if any(a.shape != SHAPE for a in grid):
        raise ValueError('Unexpected elevation dimensions')
    known = np.isfinite(height)
    if (not np.array_equal(known, np.isfinite(age)) or
            not np.array_equal(known, confidence > 0)):
        raise ValueError('Inconsistent unknown elevation cells')
    packet = np.zeros((*SHAPE, 3), dtype='<i2')
    packet[..., 2] = -1  # Unknown cannot be mistaken for a measured zero.
    values = np.column_stack([a[known] for a in grid])
    values = np.rint(1000*values)
    if np.any(np.abs(values) > 32767):
        raise ValueError('Map value outside replay encoding range')
    packet[known] = values
    source = source_tick(tick)
    ages = packet[..., 2][known]
    if ages.size and (source is None or ages.min() < (tick-source)*STEP_MS):
        raise ValueError('Map contains an undelivered exposure')
    observed = 0 if source is None else int(np.count_nonzero(ages == (tick-source)*STEP_MS))
    return packet, dict(live=observed, memory=int(ages.size)-observed,
                        unknown=int(known.size-ages.size))


class MapRecorder(Recorder):
    """Take a snapshot immediately after each real control decision."""
    def __init__(self, driver):
        if not getattr(driver, 'uses_grid', False):
            raise ValueError('Expected a D1 elevation checkpoint')
        super().__init__(driver, 'auto')
        self.grids, self.frames, self.captures = [], [], []

    def step(self, tick, body, speed, gravity, depth, base):
        result = super().step(tick, body, speed, gravity, depth, base)
        terrain = self.driver.map
        if depth is not None:
            _, y, _, valid = project(depth, gravity)
            self.captures.append(dict(tick=tick, valid=int(np.count_nonzero(depth)),
                                      in_bounds=int(np.count_nonzero(valid & (np.abs(y)<.50)))))
        packet, stats = grid_packet(terrain.grid(), tick)
        self.grids.append(packet)
        self.frames.append(dict(tick=tick, source=source_tick(tick),
                                offset_m=terrain.station*DX-terrain.travel,
                                command_mps=float(body[0]), inertial_mps=float(speed),
                                correction=np.asarray(self.driver.lift.correction).tolist(),
                                issued=np.asarray(result[1]).tolist(), **stats))
        return result


def recast(model, frames, capture):
    """Match all captured Z16 samples and project wheel centres into the map axes."""
    data = mj.MjData(model)
    ids = model_ids(model)
    camera = Depth(full=True)
    images = []
    if len(frames) != len(capture.frames)+1:
        raise ValueError('Expected exactly one final pose without a decision')
    for tick, (frame, state) in enumerate(zip(frames, capture.frames)):
        if ('z_mm' in frame) != (tick % INTERVAL == 0) or tick != state['tick']:
            raise ValueError(f'Inconsistent exposure or decision at tick {tick}')
        data.qpos[:] = frame['q']
        mj.mj_forward(model, data)
        rot = data.xmat[ids.base_body].reshape(3, 3)
        wheels = data.geom_xpos[list(ids.wheel_geoms)] - data.xpos[ids.base_body]
        xy = (wheels @ rot @ level_axes(-rot[2]))[:, :2]
        state.update(wheels_m=xy.round(6).tolist(), actual_mps=frame['v'])
        if 'z_mm' in frame:
            image = camera.read(model, data)
            np.testing.assert_array_equal(image[np.ix_(VS, U)], frame['z_mm'],
                                          err_msg=f'Z16 mismatch at tick {tick}')
            images.append(image)
    if len(images) != len(capture.captures):
        raise ValueError('Missing D435 exposure')
    return np.stack(images)


def pack(data):
    return base64.b64encode(gzip.compress(data.tobytes(), compresslevel=5, mtime=0)).decode()


def demo(out, weights):
    case = json.loads((HERE/'results/drive/cases.json').read_text())['mid']
    world = course('stairs', d435=True)
    driver = MapRecorder(TimingDriver(case['seed'], weights, d435=True))
    brake = START+round(5./case['speed']/DT)
    row, detail, frames = episode(world, driver, case['speed'], brake, case['x'],
                                  trace=True, audit_type=PaceAudit)
    driver.annotate(row, detail)
    images = recast(world.model, frames, driver)
    grids = np.stack(driver.grids)
    data = dict(case=case, weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                step_ms=STEP_MS, interval=INTERVAL, delay=DELAY,
                camera=dict(width=W, height=H, K=K.tolist(), u=U.tolist(), v=VS.tolist(),
                            matched_samples=len(images)*len(U)*len(VS)),
                grid=dict(x=X.tolist(), y=Y.tolist(), dx=DX, dy=DY,
                          tracks=np.reshape(COLUMNS, (PATCH[2], PATCH[3])).tolist(),
                          window=[6, 6+PATCH[0]*PATCH[1]]),
                action_limits=LIMIT.tolist(),
                action_order=['front_hip_rad', 'front_knee_rad', 'front_wheel_rad_s',
                              'rear_hip_rad', 'rear_knee_rad', 'rear_wheel_rad_s'],
                result=row, risers=detail, exposures=driver.captures, frames=driver.frames)
    meta = json.dumps(data, allow_nan=False, separators=(',', ':'))
    html = (HERE/'elevation_viewer.html').read_text()
    html = html.replace('__META__', meta.replace('<', r'\u003c'))
    html = html.replace('__GRIDS__', pack(grids)).replace('__DEPTH__', pack(images))
    out.mkdir(exist_ok=True, parents=True)
    (out/'demo.json').write_text(meta+'\n')
    (out/'D1-Elevation.html').write_text(html)
    print(f"#{case['case']} · {len(grids)} maps · {len(images)} D435 frames · "
          f"{data['camera']['matched_samples']} Z16 samples checked · {len(html.encode())/1e6:.2f} MB")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    demo(args.out, args.weights)
