"""Use recorded first returns and body poses to time the perception/control sequence after the run."""
import numpy as np

from tools91.launch91 import ROOT, read, require
from tools100.sensor100 import _grid


def step_returns(trace, bounds):
    """Yield the capture tick, valid world-frame points, and offline step-surface labels."""
    spec = read(ROOT/'docs/experiments100/pointcloud_density.json')['geometry']
    directions = _grid(spec)[0]
    origins = np.repeat(np.array(spec['mounts_m']), len(directions), axis=0)
    directions = np.tile(directions, (len(spec['mounts_m']), 1))
    low, high = bounds
    for i, k in enumerate(trace['capture_tick']):
        q = trace['qpos'][k]
        local = (origins + directions*trace['range_m'][i, :, None])[trace['range_valid'][i]]
        # Rotate body-frame returns into the surveyed terrain frame for offline attribution only.
        w, xyz = q[3], q[4:7]
        points = local + 2*np.cross(xyz, np.cross(xyz, local) + w*local) + q[:3]
        x, y, z = points.T
        tol = 1e-6
        top = (x >= low-tol) & (x <= high+tol) & (abs(z-.030) <= tol)
        face = (abs(x-low) <= tol) & (z >= -tol) & (z <= .030+tol)
        yield int(k), points, (top | face) & (abs(y) <= 1.4+tol)


def first_step_packet(trace, bounds):
    for k, _, step_hits in step_returns(trace, bounds):
        hits = int(step_hits.sum())
        if hits:
            delivery = np.flatnonzero(trace['capture_used'] == k)
            return dict(capture_tick=int(k), delivery_tick=int(delivery[0]) if len(delivery) else None, hits=hits)
    return dict(capture_tick=None, delivery_tick=None, hits=0)


def _first_difference(old, new, key, atol):
    count = min(len(old[key]), len(new[key]))
    difference = np.abs(np.asarray(new[key][:count], float) - np.asarray(old[key][:count], float))
    changed = np.flatnonzero((difference > atol).reshape(count, -1).any(axis=1))
    return int(changed[0]) if len(changed) else None


def paired_timing(seed, candidate, old_result, new_result):
    baseline = ROOT/f'reports/compound117/parking_{seed}/trace.npz'
    with np.load(baseline, allow_pickle=False) as original, np.load(candidate, allow_pickle=False) as moved:
        wanted = ('qpos','qvel','capture_tick','capture_used','range_m','range_valid','preview_actor_vx',
                  'actor_frame_command','applied_lift_fk','applied')
        old, new = ({key: source[key] for key in wanted} for source in (original, moved))
    for key in ('qpos','qvel'):
        np.testing.assert_array_equal(old[key][0], new[key][0])
    pair = {}
    for key, trace, bounds, record in [('original',old,(5.12,5.88),old_result),('shifted',new,(5.04,5.80),new_result)]:
        first = first_step_packet(trace, bounds)
        edge = record['lidar']['end_tick_exclusive']
        arrived = first['delivery_tick']
        if arrived is not None:
            require(arrived == first['capture_tick']+2, 'step packet delivery differs from the recorded sensor clock')
        pair[key] = dict(first_measured_step=first, edge_tick=edge,
                         loaded_contact_tick=record['lidar']['first_loaded_platform_touch_tick'],
                         preview_lead_s=(edge-arrived)/50 if edge is not None and arrived is not None else None)
    # Origins and sensor histories coincide until the step shift changes a valid observation.
    n = min(len(old['capture_tick']), len(new['capture_tick']))
    np.testing.assert_array_equal(old['capture_tick'][:n],new['capture_tick'][:n])
    ov, nv = old['range_valid'][:n], new['range_valid'][:n]
    changed = (ov != nv) | (ov & nv & (abs(old['range_m'][:n]-new['range_m'][:n]) > 1e-8))
    packet_ids = np.flatnonzero(changed.any(axis=1))
    pair['first_changed_valid_packet_tick'] = int(old['capture_tick'][packet_ids[0]]) if len(packet_ids) else None
    pair['first_different_tick'] = {key:_first_difference(old,new,key,tol) for key,tol in
        [('preview_actor_vx',2e-7),('actor_frame_command',4e-7),('applied_lift_fk',1e-8),
         ('applied',1e-7),('qpos',1e-9)]}
    return pair
