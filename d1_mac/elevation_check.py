"""Sensor-only checks on analytic terrain, without locomotion or hardware claims.

A pinhole renderer computes the first ray/surface intersection in world axes.
It shares the fixed D435 calibration, but neither unprojects points with the
mapper nor uses its level transform, visibility mask or height estimates to
generate reference geometry. The mapper receives only depth, IMU and odometry.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .d435 import H, K, PITCH, T_BODY_CAMERA, VS, W
from .elevation import ElevationMap, X, Y

U = np.arange(0, W, 8)
BASE_Z = .454374
DX, DY = .025, .05
XX, YY = np.meshgrid(X, Y, indexing='ij')


@dataclass(frozen=True)
class Scene:
    name: str
    # A ramp plane, or a horizontal floor with an optional step at x=edge.
    # Positive y is the robot's left. Positive body pitch points down.
    left: float = 0.
    right: float = 0.
    edge: float = 1.20
    grade_x: float = 0.
    grade_y: float = 0.
    pitch_deg: float = 0.
    roll_deg: float = 0.

    def floor(self, x, y):
        step = np.where(y >= 0., self.left, self.right)
        return self.grade_x*x + self.grade_y*y + np.where(x >= self.edge, step, 0.)

    def boundary(self, x, y):
        mask = np.zeros_like(x, dtype=bool)
        if self.left or self.right:
            mask |= abs(x-self.edge) <= DX
        if self.left != self.right:
            mask |= (x >= self.edge) & (abs(y) <= DY)
        return mask


SCENES = (
    Scene('flat'),
    Scene('ramp', grade_x=.10),
    Scene('cross_slope', grade_x=-.06, grade_y=.08),
    Scene('up30', .03, .03),
    Scene('up50', .05, .05),
    Scene('up70', .07, .07),
    Scene('down50', -.05, -.05),
    Scene('left_only', .05, 0.),
    Scene('asymmetric', .07, .03),
    Scene('nose_up', .05, .05, pitch_deg=-10.),
    Scene('nose_down', .05, .05, pitch_deg=10.),
    Scene('banked', .03, .07, pitch_deg=-5., roll_deg=7.),
)


def pose(pitch_deg, roll_deg):
    p, r = np.radians([pitch_deg, roll_deg])
    c, s, a, b = np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    return np.array([[c, s*b, s*a], [0., a, -b], [-s, c*b, c*a]])


def render(scene, *, travel=0., heave=0., full=False):
    """Quantized optical Z (m), projected gravity and sparse horizontal-surface hits."""
    u, v = np.meshgrid(np.arange(W) if full else U, np.arange(H) if full else VS)
    right, down = (u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1]
    c, s = np.cos(np.radians(PITCH)), np.sin(np.radians(PITCH))
    # Ray parameter is optical Z, not Euclidean range. No normalization.
    body = np.stack((c-s*down, -right, -s-c*down), axis=-1)
    rotation = pose(scene.pitch_deg, scene.roll_deg)
    dx, dy, dz = (body @ rotation.T).transpose(2, 0, 1)
    ox, oy, oz = rotation @ T_BODY_CAMERA + [travel, 0., BASE_Z+heave]
    h0 = oz-scene.grade_x*ox-scene.grade_y*oy
    dh = dz-scene.grade_x*dx-scene.grade_y*dy
    z = np.full(u.shape, np.inf)
    top = np.zeros_like(z, dtype=bool)

    def hit(t, inside, is_top):
        good = (t > 0.) & (t < z) & inside
        z[good], top[good] = t[good], is_top

    with np.errstate(divide='ignore', invalid='ignore'):
        t = -h0/dh
        hit(t, ox+t*dx < scene.edge, True)
        for rise, left in ((scene.left, True), (scene.right, False)):
            t = (rise-h0)/dh
            hit(t, (ox+t*dx >= scene.edge) & ((oy+t*dy >= 0.) == left), True)
        # Occlusion by the front wall or a wall along the lane split.
        t = (scene.edge-ox)/dx
        step = np.where(oy+t*dy >= 0., scene.left, scene.right)
        h = h0+t*dh
        hit(t, (h >= np.minimum(0., step)) & (h <= np.maximum(0., step)), False)
        if scene.left != scene.right:
            t = -oy/dy
            h = h0+t*dh
            hit(t, (ox+t*dx >= scene.edge) & (h >= min(scene.left, scene.right))
                & (h <= max(scene.left, scene.right)), False)
    mm = np.rint(1000.*z)
    valid = (mm >= 180.) & (mm <= 5000.)
    use = valid & top
    hits = np.column_stack((ox+z[use]*dx[use], oy+z[use]*dy[use]))
    return np.where(valid, mm/1000., 0.), -rotation[2], hits


def direct_cells(hits):
    """Which top-surface cells have a geometric sample before depth rounding?"""
    indices = np.floor((hits-[X[0]-DX/2, Y[0]-DY/2])/[DX, DY]).astype(int)
    inside = ((indices >= 0) & (indices < XX.shape)).all(axis=1)
    mask = np.zeros(XX.shape, dtype=bool)
    mask[tuple(indices[inside].T)] = True
    return mask


def check_map(m):
    h, conf, age = (v.copy() for v in m.grid())
    if any(v.shape != XX.shape for v in (h, conf, age)):
        raise ValueError('Unexpected map size')
    known = np.isfinite(h)
    if not np.isfinite(conf).all() or np.any((conf < 0.) | (conf > 1.)) or np.any((conf > 0.) != known):
        raise ValueError('Inconsistent height and confidence')
    if not np.isnan(h[~known]).all() or not np.isfinite(age[known]).all() or np.any(age[known] < 0.):
        raise ValueError('Unknown cells must stay NaN and observed ages must be nonnegative')
    return h, conf, age


def score(h, truth, region):
    n = int(region.sum())
    delta = (h-truth)[region & np.isfinite(h)]*1000.
    k = len(delta)
    return dict(cells=n, valid=k, unknown=n-k, coverage=k/n if n else None,
                mae_mm=float(np.mean(abs(delta))) if k else None,
                rmse_mm=float(np.sqrt(np.mean(delta**2))) if k else None,
                p95_mm=float(np.percentile(abs(delta), 95)) if k else None,
                max_abs_mm=float(max(abs(delta))) if k else None,
                bias_mm=float(np.mean(delta)) if k else None)


def analyze(scene):
    image, gravity, hits = render(scene)
    mapper = ElevationMap()
    for tick in range(3):
        mapper.update(tick, 0., gravity, image if tick == 0 else None)
    h, conf, age = check_map(mapper)
    truth = scene.floor(XX, YY)-BASE_Z
    direct = direct_cells(hits)
    edge = scene.boundary(XX, YY)
    regions = dict(all=np.ones_like(edge), direct=direct, interior=~edge, boundary=edge,
                   unsampled=~direct, behind_body=XX<0., near_blind=(XX>=0.) & (XX<.50))
    for side, lane in [('left', YY>=DY), ('right', YY<=-DY)]:
        regions[side] = lane & (XX>=scene.edge+DX) & (XX<scene.edge+.5)
    stats = {k:score(h, truth, mask) for k,mask in regions.items()}
    # Compare plateau offsets relative to the known ramp, with transitions excluded.
    offset = h + BASE_Z - scene.grade_x*XX - scene.grade_y*YY
    for side in ('left', 'right'):
        cells = offset[regions[side] & np.isfinite(h)]
        stats[side]['median_offset_mm'] = float(1000.*np.median(cells)) if len(cells) else None
    arrays = dict(height_m=h, truth_m=truth, confidence=conf, age_s=age,
                  direct=direct, depth_mm=np.rint(image*1000.).astype('uint16'))
    return dict(scene=asdict(scene), nonzero_pixels=int(np.count_nonzero(image)), **stats), arrays


def memory_check():
    """Zero depth and dropped exposures must not erase or refresh a prior map."""
    scene = Scene('memory', .05, .05)
    image, gravity, _ = render(scene)
    mapper = ElevationMap()
    snapshots = {}
    expired = None
    valid_after = None
    for tick in range(308):
        packet = image if tick in (0, 305) else np.zeros_like(image) if tick == 5 else None
        mapper.update(tick, 0., gravity, packet)
        h, conf, age = check_map(mapper)
        valid = np.isfinite(h)
        if tick == 2:
            first = h
        if tick >= 2 and tick < 305:
            if not valid.any() and expired is None:
                expired = tick
            if valid.any():
                valid_after = tick
        if tick in (0, 1, 2, 7, 25, 50, 299, 300, 301, 302, 303, 304, 305, 306, 307):
            snapshots[str(tick)] = dict(valid=int(valid.sum()), time_s=tick*.02,
                mean_age_s=float(np.mean(age[valid])) if valid.any() else None,
                mean_confidence=float(np.mean(conf[valid])) if valid.any() else None)
        if tick == 25:
            unchanged = bool(np.array_equal(first, h, equal_nan=True))
    return dict(exposures=[0, 305], all_zero_frame=5, snapshots=snapshots,
                unchanged_after_500ms=unchanged, first_empty_tick=expired, last_valid_tick=valid_after)


def moving_check():
    """Carry an asymmetric step through the blind zone using exact odometry only."""
    scene = Scene('coast', .07, .03)
    image, gravity, _ = render(scene)
    mapper = ElevationMap()
    result = {}
    for tick in range(101):
        mapper.update(tick, .5, gravity, image if tick==0 else None)
        if tick not in (2, 25, 50, 100):
            continue
        h, _, _ = check_map(mapper)
        travel = .5*.02*tick
        world_x = XX+travel
        truth = scene.floor(world_x, YY)-BASE_Z
        band = ~scene.boundary(world_x, YY)
        result[str(tick)] = dict(travel_m=travel,
                all=score(h, truth, np.ones_like(band)), interior=score(h, truth, band),
                near_blind=score(h, truth, band & (XX>=0.) & (XX<.50)))
    return result


def registration_check():
    """Two different camera poses share the same static, 50 mm step."""
    first = Scene('first', .05, .05)
    second = Scene('second', .05, .05, pitch_deg=-5., roll_deg=7.)
    mapper = ElevationMap()
    for tick in range(23):
        packet = None
        gravity = np.array([0., 0., -1.])
        if tick == 0:
            packet, gravity, _ = render(first)
        elif tick == 20:
            packet, gravity, _ = render(second, travel=.20, heave=.04)
        # The later IMU packet is deliberately different. The exposure pose
        # should be used for levelling even though the image arrives later.
        mapper.update(tick, .5, gravity, packet)
    h, _, age = check_map(mapper)
    world_x = XX+.22
    truth = first.floor(world_x, YY)-BASE_Z
    interior = ~first.boundary(world_x, YY)
    return dict(exposures=[0, 20], second_pitch_deg=second.pitch_deg,
                second_roll_deg=second.roll_deg, second_heave_mm=40.,
                speed_mps=.50, evaluation_tick=22, all=score(h, truth, np.ones_like(interior)),
                interior=score(h, truth, interior),
                refreshed_interior=score(h, truth, interior & (age < .05)))


def evaluate(out):
    stats = dict(scope='Synthetic rectified D435 projection. No hardware, locomotion or policy test.',
                 calibration=dict(K=K.tolist(), mount_pitch_deg=PITCH,
                                  camera_body_m=T_BODY_CAMERA.tolist(), base_z_m=BASE_Z,
                                  u=U.tolist(), v=VS.tolist(), optical_z_mm=[180, 5000]),
                 definition=dict(height='Cell-center surface elevation relative to the initial body origin.',
                                 coverage='Valid cells divided by all cells in each region.',
                                 errors='Cell-center height errors among valid cells only.',
                                 direct='Cell with a visible non-wall ray hit before mm rounding.',
                                 boundary='Within 25 mm of a step or 50 mm of a lateral discontinuity.',
                                 unsampled='No direct top-surface sample. May include walls and filtered estimates.',
                                 lateral='Left and right start 50 mm from the center, 25 to 500 mm past the edge.'),
                 scenes={}, memory=memory_check(), moving=moving_check(),
                 registration=registration_check())
    outputs = dict(x_m=X, y_m=Y)
    for scene in SCENES:
        s, arrays = analyze(scene)
        stats['scenes'][scene.name] = s
        outputs.update({scene.name+'_'+k:v for k,v in arrays.items()})
        print(scene.name, s['all']['valid'], '/', s['all']['cells'],
              'MAE (mm)', s['all']['mae_mm'], 'interior', s['interior']['mae_mm'])
    heights, values, direct = (np.stack([outputs[scene.name+'_'+key] for scene in SCENES])
                               for key in ('height_m','truth_m','direct'))
    stats['pooled'] = dict(all=score(heights, values, np.ones_like(direct)),
                           direct=score(heights, values, direct))
    out.mkdir(parents=True, exist_ok=True)
    (out/'perception.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(out/'perception.npz', **outputs)
    return stats


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    evaluate(parser.parse_args().out)
