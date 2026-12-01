"""Paired R118 lidar returns at identical poses and causal replay on the recorded encoder history."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

from tools91.launch91 import ROOT, digest, read, require
from tools94.common94 import arrays, write
from tools100.sensor100 import _grid, _rays
from tools110.course import TICKS, X_GRID, Y_GRID, command
from tools111.control import Packet, Preview, SPEED_GAIN, WheelOdometry, body_to_level, yaw_from_quat
from tools111.course import ground, install_heightfield, make_scene, step_bounds
from tools111.kinematics import vendor_targets
from tools116.response_replay import RELEASE_SLEW, trim_at_recorded_states
from tools116.wiring import ArchiveGeometry


INDEX = ROOT / "reports/compound118/results.json"
INDEX_SHA = "9dc5c37bf7966ceeb24c5453bb9a44eaa9a6431136dcb436548526a743ea7f51"
SENSOR = ROOT / "docs/experiments100/pointcloud_density.json"
SENSOR_SHA = "d7a65f1184c5f205d1e87c50b9f91d51f272548d9aa41ba7b498f2d0589cf5ca"
SEEDS = (2087901246, 1309793742, 1423741533)
CAPTURES = (250, 259, 267, 275)
ARMS = ("with_platform", "without_platform")
START = 261
BEAMS = 520
RANGE_ATOL = 1e-9
SPEED_FLOOR = 2e-7
LIFT_FLOOR = 1e-8
COUNT_SHAPE = (len(SEEDS), len(ARMS), len(CAPTURES), 2, 2)


def _sources():
    require(digest(INDEX) == INDEX_SHA and digest(SENSOR) == SENSOR_SHA, "changed source index or beam geometry")
    index = read(INDEX)
    require([r["seed"] for r in index["cases"]] == list(SEEDS), "different blind roster")
    cases = []
    for row in index["cases"]:
        seed = row["seed"]
        stage = f"blind_{seed}"
        source = INDEX.parent / stage
        attempt = index["attempts"][index["stages"][stage]["attempt"]]
        receipt = read(source / "report.json")
        hashes = attempt["files"]
        require(attempt["status"] == row["stage_status"] == receipt["status"] == receipt["result"]["status"]
                == "COMPLETE" and row["complete_horizon"] and receipt["stage"] == stage and
                receipt["result"]["seed"] == seed and receipt["result"]["layout"] == "development" and
                row["motion"]["ticks"] == TICKS and digest(source / "report.json") == hashes["report.json"] and
                digest(source / "trace.npz") == row["trace_sha256"] == hashes["trace.npz"] ==
                receipt["result"]["trace_sha256"] == receipt["files"]["trace.npz"], "incomplete or unbound R118 start")
        with np.load(source / "trace.npz", allow_pickle=False) as trace:
            z = dict(trace)
        np.testing.assert_allclose(z["time"], np.arange(TICKS+1)/50., atol=1e-9, rtol=0.)
        due = [k for k in range(TICKS) if not k or 6*k//50 != 6*(k-1)//50]
        np.testing.assert_array_equal(z["capture_tick"], due)
        require(z["range_m"].shape == (len(due), BEAMS) and z["raw"].shape == (TICKS, 16),
                "incomplete cloud or actor history")
        cases.append((row, z, hashes["report.json"]))
    return cases


def _remove_platform(tree):
    world = tree.find("worldbody")
    boxes = world.findall("geom[@name='platform111']")
    require(len(boxes) == 1 and boxes[0].get("type") == "box", "original platform missing")
    world.remove(boxes[0])


def _field_digest(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest()


def _models(mj, folder):
    require(mj.__version__ == "3.3.0", "different native ray implementation")
    with TemporaryDirectory(prefix="scene-", dir=folder) as temp:
        original = make_scene(temp, "development")
        tree = ET.parse(original)
        _remove_platform(tree)
        removed = original.with_name("compound119_no_platform.xml")
        tree.write(removed, encoding="utf-8", xml_declaration=True)
        models = []
        for arm, path in zip(ARMS, (original, removed), strict=True):
            with (folder / f"{arm}.xml").open("xb") as artifact:
                artifact.write(path.read_bytes())
            model = mj.MjModel.from_xml_path(str(path))
            install_heightfield(model, "development")
            models.append(model)
        require(models[0].ngeom == models[1].ngeom+1 and models[0].nhfield == models[1].nhfield == 1,
                "unexpected compiled geometry change")
        np.testing.assert_array_equal(models[0].hfield_data, models[1].hfield_data)
        write(folder / "scene.json", dict(mujoco_version=mj.__version__, removed="platform111",
              ngeom=[int(m.ngeom) for m in models], heightfield_sha256=[_field_digest(m.hfield_data) for m in models]))
        return models


class _RayCount:
    """Count each native call on both sides of invocation, including an interrupted packet."""

    def __init__(self, mj, counter, returns):
        self.mj = mj
        self.counter = counter
        self.returns = returns

    def mj_ray(self, model, data, origin, direction, geom_group, include_static, body, geom_id):
        group = 0 if include_static else 1
        counts = self.counter[group]
        require(counts[0] < BEAMS, "packet ray limit exceeded")
        index = int(counts[0])
        counts[0] += 1
        distance = self.mj.mj_ray(model, data, origin, direction, geom_group, include_static, body, geom_id)
        self.returns[group, index] = distance
        counts[1] += 1
        return distance


def _sensor():
    geom = read(SENSOR)["geometry"]
    beams = _grid(geom)[0]
    mounts = np.asarray(geom["mounts_m"])
    require(beams.shape == (BEAMS//2, 3) and mounts.shape == (2, 3), "wrong capture geometry")
    return geom, beams, mounts


def _casts(mj, models, states, z, sensors, counters, returns):
    _, beams, mounts = sensors
    qpos = z["qpos"][list(CAPTURES)]
    for index, pose in enumerate(qpos):
        for arm, (model, data) in enumerate(zip(models, states, strict=True)):
            data.qpos[:] = pose
            mj.mj_fwdPosition(model, data)
            require(data.time == 0., "fixed-pose clock advanced")
            base = model.body("base_link").id
            rotation = data.xmat[base].reshape(3, 3)
            directions = np.ascontiguousarray(beams @ rotation.T)
            counter = _RayCount(mj, counters[arm, index], returns[arm, index])
            for mount in mounts:
                origin = data.xpos[base] + rotation @ mount
                _rays(counter, model, data, origin, directions, True)
                _rays(counter, model, data, origin, directions, False)
    return dict(capture_tick=np.asarray(CAPTURES), qpos_at_capture=qpos,
                range_m=returns[:, :, 0], moving_range_m=returns[:, :, 1])


def _masks(ranges, moving, geom):
    require(np.isfinite(ranges).all() and np.isfinite(moving).all(), "nonfinite native return")
    self_hit = (moving >= 0.) & (abs(moving-ranges) <= 1e-8)
    valid = (ranges >= geom["range_min_m"]) & (ranges <= geom["range_max_m"]) & ~self_hit
    return self_hit, valid


def _replay(z, ranges, valid, sensors, chain):
    """From tick zero, with the recorded onboard wheel queries, IMU and raw manufacturer actions."""
    geom, beams, mounts = sensors
    cloud_ticks = z["capture_tick"]
    original_vis = ((z["range_m"] >= geom["range_min_m"]) & (z["range_m"] <= geom["range_max_m"])
                    & ~z["self_hit"])
    np.testing.assert_array_equal(z["range_valid"], original_vis)
    # Substitution is confined to four acquisition events. Both branches retain all 68 other packets.
    full_ranges, full_valid = z["range_m"].copy(), z["range_valid"].copy()
    positions = np.searchsorted(cloud_ticks, CAPTURES)
    np.testing.assert_array_equal(cloud_ticks[positions], CAPTURES)
    full_ranges[positions], full_valid[positions] = ranges, valid
    origins = np.repeat(mounts, len(beams), axis=0)
    directions = np.tile(beams, (len(mounts), 1))
    reference = yaw_from_quat(z["imu_quat"][0])
    odom = WheelOdometry(reference)
    preview = Preview("both", SPEED_GAIN)
    vx, wz, travel = (np.empty(TICKS) for _ in range(3))
    lift, coverage = np.empty((TICKS, 4)), np.empty((TICKS, 2), dtype=int)
    packet_tick = np.empty(TICKS, dtype=int)
    idx, pending = 0, None
    for k in range(TICKS):
        quat, wheel_xy = z["imu_quat"][k], z["wheel_query_xy"][k]
        yaw = yaw_from_quat(quat)
        odom.update(yaw, z["encoder_wheel_rad_s"][k])
        if idx < len(cloud_ticks) and k == cloud_ticks[idx]:
            points = (origins + directions*full_ranges[idx, :, None]) @ body_to_level(quat)
            points[~full_valid[idx]] = np.nan
            pending = Packet(k, points, odom.xy.copy(), yaw)
            idx += 1
        if pending is not None and k == pending.tick+2:
            preview.observe(k, pending, odom, wheel_xy)
            pending = None
        vx[k], wz[k], lift[k] = preview.targets(k, command(k), reference, odom, wheel_xy)
        packet_tick[k], coverage[k], travel[k] = preview.last_packet, preview.coverage, odom.travel
    np.testing.assert_array_equal(packet_tick, z["capture_used"])
    np.testing.assert_allclose(wz, z["actor_wz"], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(travel, z["odom_travel"], atol=1e-12, rtol=0.)
    # Hold the native encoder trim fixed to isolate the effect of the four lidar packets at the actor input.
    increment = z["velocity_trim"]
    native_vx = .5*(2.*(vx+increment)).astype(np.float32).astype(float)
    common_vx = .5*(2.*(z["base_cmd"]+increment)).astype(np.float32).astype(float)
    issued = chain.lift(vendor_targets(z["raw"]), lift)[:, :, 2]
    servo = np.vstack((np.zeros(4), issued[:-1]))
    return dict(capture_used=packet_tick, coverage=coverage, preview_vx_m_s=vx, actor_vx_m_s=native_vx,
                slowdown_m_s=common_vx-native_vx, target_lift_m=lift, issued_lift_fk_m=issued, servo_lift_fk_m=servo)


def _paired(z, raw, sensors):
    geom = sensors[0]
    expected_shape = (len(ARMS), len(CAPTURES), BEAMS)
    require(raw["range_m"].shape == raw["moving_range_m"].shape == expected_shape, "wrong paired ray dimensions")
    np.testing.assert_array_equal(raw["capture_tick"], CAPTURES)
    np.testing.assert_array_equal(raw["qpos_at_capture"], z["qpos"][list(CAPTURES)])
    shadow, valid = _masks(raw["range_m"], raw["moving_range_m"], geom)
    np.testing.assert_allclose(raw["moving_range_m"][0], raw["moving_range_m"][1], atol=RANGE_ATOL, rtol=0.)
    poses = np.searchsorted(z["capture_tick"], CAPTURES)
    np.testing.assert_allclose(raw["range_m"][0], z["range_m"][poses], atol=RANGE_ATOL, rtol=0.)
    np.testing.assert_array_equal(shadow[0], z["self_hit"][poses])
    np.testing.assert_array_equal(valid[0], z["range_valid"][poses])
    chain = ArchiveGeometry()
    # Only joint encoders and the IMU enter the original wheel-track query. Verify the stored derived signal.
    centers = chain.forward(z["qpos"][:-1, 7:])[0]
    levels = np.stack([body_to_level(q) for q in z["imu_quat"]])
    np.testing.assert_allclose((centers @ levels)[:, :, :2], z["wheel_query_xy"], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(trim_at_recorded_states(z["encoder_wheel_rad_s"], z["preview_actor_vx"], RELEASE_SLEW),
                               z["velocity_trim"], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(z["base_cmd"], SPEED_GAIN*np.array([command(k) for k in range(TICKS)]))
    arms = [_replay(z, r, v, sensors, chain) for r, v in zip(raw["range_m"], valid, strict=True)]
    paired = dict(self_hit=shadow, range_valid=valid, **{k: np.stack([a[k] for a in arms]) for k in arms[0]})
    for key in arms[0]:
        np.testing.assert_array_equal(paired[key][0, :CAPTURES[0]+2], paired[key][1, :CAPTURES[0]+2])
    np.testing.assert_array_equal(paired["servo_lift_fk_m"][0, :CAPTURES[0]+3],
                                  paired["servo_lift_fk_m"][1, :CAPTURES[0]+3])
    for key in ("slowdown_m_s", "target_lift_m", "issued_lift_fk_m", "servo_lift_fk_m"):
        paired["delta_"+key] = paired[key][0]-paired[key][1]
    return paired


def _first(mask):
    ticks = np.flatnonzero(mask)
    return int(ticks[0]) if len(ticks) else None


def _runs(mask, start):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return [[int(a+start), int(b+start)] for a, b in zip(np.flatnonzero(changes > 0),
                                                         np.flatnonzero(changes < 0), strict=True)]


def _effect(delta, floor, end):
    values = delta[START:end]
    high, low = int(np.argmax(values)), int(np.argmin(values))
    positive, negative = _runs(values > floor, START), _runs(values < -floor, START)
    up = sum(b-a for a, b in positive)
    down = sum(b-a for a, b in negative)
    return dict(minimum=float(values[low]), minimum_tick=START+low, maximum=float(values[high]),
                maximum_tick=START+high, last_pre_edge_value=float(values[-1]), last_pre_edge_tick=end-1,
                floor=floor, positive_ticks=up, negative_ticks=down, within_floor_ticks=len(values)-up-down,
                positive_duration_ms=20*up, negative_duration_ms=20*down, positive_runs=positive, negative_runs=negative,
                interpretation="mixed" if up and down else "additional" if up else "opposite" if down else "within_floor")


def _maxerr(a, b):
    return float(np.max(np.abs(a-b)))


def _summarize(row, z, report_hash, path, p):
    captures = np.searchsorted(z["capture_tick"], CAPTURES)
    source_vx = .5*z["actor_frame_command"][:, 0].astype(float)
    common = .5*(2.*(z["base_cmd"]+z["velocity_trim"])).astype(np.float32).astype(float)
    originals = dict(preview_vx_m_s=z["preview_actor_vx"], actor_vx_m_s=source_vx, slowdown_m_s=common-source_vx,
                     target_lift_m=z["lift_demand"], issued_lift_fk_m=z["issued_lift_fk"], servo_lift_fk_m=z["applied_lift_fk"])
    errors = {key: _maxerr(p[key][0], native) for key, native in originals.items()}
    for key, value in errors.items():
        require(value < (SPEED_FLOOR if key.endswith("m_s") else LIFT_FLOOR), "original replay residual: "+key)
    np.testing.assert_array_equal(p["coverage"][0], z["coverage"])
    np.testing.assert_array_equal(p["capture_used"][0], z["capture_used"])
    np.testing.assert_array_equal(p["actor_vx_m_s"][0], source_vx)
    np.testing.assert_array_equal(z["applied_lift_fk"], np.vstack((np.zeros(4), z["issued_lift_fk"][:-1])))
    packets = []
    for i, k in enumerate(CAPTURES):
        both = p["range_valid"][0, i] & p["range_valid"][1, i]
        different_validity = p["range_valid"][0, i] != p["range_valid"][1, i]
        changed = abs(p["range_m"][0, i]-p["range_m"][1, i]) > RANGE_ATOL
        packets.append(dict(capture_tick=k, delivery_tick=k+2, first_return_changed=int(changed.sum()),
                            different_validity=int(different_validity.sum()), both_valid_changed=int((both & changed).sum()),
                            visible_changes=int((different_validity | (both & changed)).sum()),
                            original_range_error_m=_maxerr(p["range_m"][0, i], z["range_m"][captures[i]])))
    extent = _first(z["front_extent_x"][1:] >= step_bounds("development")[0])
    touch = _first(z["front_platform_touch"])
    require(extent == row["lidar"]["first_front_extent_tick"] and touch == row["lidar"]["first_loaded_platform_touch_tick"]
            and extent is not None and touch is not None, "unverified original arrival")
    end = min(extent, touch)
    require(START < end == row["lidar"]["end_tick_exclusive"], "no registered pre-edge interval")
    delta = {key: p[key][0]-p[key][1] for key in ("slowdown_m_s", "target_lift_m", "issued_lift_fk_m", "servo_lift_fk_m")}
    signals = {key: {side:_effect(v[:, j], LIFT_FLOOR, end) for j, side in enumerate(("FL", "FR"))}
               for key, v in delta.items() if key != "slowdown_m_s"}
    signals["slowdown_m_s"] = _effect(delta["slowdown_m_s"], SPEED_FLOOR, end)
    first = next((k["capture_tick"] for k in packets if k["visible_changes"]), None)
    first_delivery = first+2 if first is not None else end
    prefix_speed = float(abs(delta["slowdown_m_s"][:first_delivery]).max())
    prefix_servo = float(abs(delta["servo_lift_fk_m"][:first_delivery+1, :2]).max())
    require(prefix_speed <= SPEED_FLOOR and prefix_servo <= LIFT_FLOOR, "difference preceded changed observations")
    return dict(seed=row["seed"], source_trace_sha256=row["trace_sha256"], source_report_sha256=report_hash,
                file=str(Path("paired_lidar") / path.name), sha256=digest(path), full_replay_ticks=TICKS,
                original_max_abs_errors=errors, first_front_extent_tick=extent, first_loaded_platform_touch_tick=touch,
                window_start_tick=START, end_tick_exclusive=end, packets=packets, first_changed_capture_tick=first,
                first_changed_delivery_tick=None if first is None else first_delivery,
                pre_first_changed_delivery_max_abs_speed_m_s=prefix_speed,
                pre_first_possible_servo_max_abs_lift_m=prefix_servo,
                first_distinguishable_speed_tick=_first(abs(delta["slowdown_m_s"][:end]) > SPEED_FLOOR),
                first_distinguishable_servo_lift_tick=_first(np.any(abs(delta["servo_lift_fk_m"][:end, :2]) > LIFT_FLOOR, axis=1)),
                signals=signals)


def verify(out: Path):
    """Read and independently replay the published packets; requires only NumPy and the hash-bound R118 archive."""
    folder = Path(out) / "paired_lidar"
    counter = np.load(folder / "ray_counts.npy", allow_pickle=False)
    require(counter.shape == COUNT_SHAPE and counter.dtype == np.dtype("<u4") and np.all(counter == BEAMS),
            "incomplete ray call accounting")
    returns = np.load(folder / "ray_returns.npy", mmap_mode="r", allow_pickle=False)
    require(returns.shape == COUNT_SHAPE[:-1]+(BEAMS,) and np.isfinite(returns).all(), "incomplete raw returns")
    left, right = (ET.parse(folder / f"{arm}.xml") for arm in ARMS)
    _remove_platform(left)
    require(ET.tostring(left.getroot()) == ET.tostring(right.getroot()), "more than the registered box changed")
    scene = read(folder / "scene.json")
    height = ground("development", X_GRID[None, :], Y_GRID[:, None], box=False)
    expected_field = _field_digest(((height+.025)/.25).reshape(-1))
    require(scene["heightfield_sha256"] == [expected_field]*2 and scene["removed"] == "platform111" and
            scene["ngeom"][0] == scene["ngeom"][1]+1 and scene["mujoco_version"] == "3.3.0", "changed sampled terrain")
    sensors, cases = _sensor(), []
    for i, (row, z, report_hash) in enumerate(_sources()):
        path = folder / f"seed_{row['seed']}.npz"
        with np.load(path, allow_pickle=False) as data:
            saved = dict(data)
        np.testing.assert_array_equal(saved["range_m"], returns[i, :, :, 0])
        np.testing.assert_array_equal(saved["moving_range_m"], returns[i, :, :, 1])
        rebuilt = _paired(z, saved, sensors)
        require(saved.keys() == rebuilt.keys() | {"capture_tick", "qpos_at_capture", "range_m", "moving_range_m"},
                "unregistered paired archive fields")
        for key, expected in rebuilt.items():
            if expected.dtype.kind in "biu" or key in ("actor_vx_m_s", "slowdown_m_s"):
                np.testing.assert_array_equal(saved[key], expected, err_msg=key)
            else:
                np.testing.assert_allclose(saved[key], expected, rtol=0., atol=1e-12, err_msg=key)
        cases.append(_summarize(row, z, report_hash, path, saved))
    speed = [c["seed"] for c in cases if c["signals"]["slowdown_m_s"]["positive_ticks"]]
    lift = [c["seed"] for c in cases if any(side["positive_ticks"] for side in c["signals"]["servo_lift_fk_m"].values())]
    return dict(source_index_sha256=INDEX_SHA, sensor_sha256=SENSOR_SHA, arms=list(ARMS), capture_ticks=list(CAPTURES),
                sign="with platform minus removed platform; positive is additional slowdown or lift",
                comparison="identical recorded IMU, wheel/joint encoders, per-tick R118 speed trim and raw actor outputs",
                decision_hz=50, reused_original_packets_per_arm_per_seed=68,
                ray_counter_axes=["seed", "arm", "capture", "scene_or_self", "started_or_returned"],
                raw_return_axes=["seed", "arm", "capture", "scene_or_self", "beam"],
                fifo_ticks=1, delivery_delay_ticks=2, speed_floor_m_s=SPEED_FLOOR, lift_floor_m=LIFT_FLOOR,
                cases=cases, speed_additional_seeds=speed, servo_front_lift_additional_seeds=lift,
                speed_additional_all_three=len(speed) == len(SEEDS), servo_front_lift_additional_all_three=len(lift) == len(SEEDS),
                counts=dict(packets=24, beams_per_packet=BEAMS, scene_rays=int(counter[..., 0, 1].sum()),
                            self_rays=int(counter[..., 1, 1].sum()), ray_queries=int(counter[..., 1].sum()),
                            native_decisions=0, actor_forwards=0, servo_updates=0, physics_substeps=0,
                            world_updates=0, policy_updates=0), scene=scene)


def run(out: Path):
    """Acquire exactly four paired fixed-pose packets for each registered blind start in a fresh child directory."""
    import mujoco as mj

    folder = Path(out) / "paired_lidar"
    folder.mkdir(exist_ok=False)
    counters = np.lib.format.open_memmap(folder / "ray_counts.npy", mode="w+", dtype="<u4", shape=COUNT_SHAPE)
    returns = np.lib.format.open_memmap(folder / "ray_returns.npy", mode="w+", dtype="<f8", shape=COUNT_SHAPE[:-1]+(BEAMS,))
    returns[:] = np.nan
    try:
        sources, sensors = _sources(), _sensor()
        models = _models(mj, folder)
        states = [mj.MjData(model) for model in models]
        for i, (row, z, _) in enumerate(sources):
            raw = _casts(mj, models, states, z, sensors, counters[i], returns[i])
            counters.flush()
            returns.flush()
            path = folder / f"seed_{row['seed']}.npz"
            arrays(path, dict(raw, **_paired(z, raw, sensors)))
        return verify(out)
    except BaseException as error:
        counters.flush()
        returns.flush()
        write(folder / "partial_counts.json", dict(error=repr(error), seeds=list(SEEDS), arms=list(ARMS),
              capture_ticks=list(CAPTURES), ray_counter_axes=["seed", "arm", "capture", "scene_or_self", "started_or_returned"],
              started=int(counters[..., 0].sum()), returned=int(counters[..., 1].sum()),
              complete_packets=int(np.all(counters == BEAMS, axis=(-1, -2)).sum())))
        raise
