"""Serialize one offline D1 player from measured mixed-course trajectories."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from d1_gpu_lab.assets import model_ids, WHEEL_RADIUS
from .view3d import geometry, renderer_files
from .visual_model import make_visual_model


def pack_depth(path, samples, camera, binary):
    """Lossless RLE of the original 16-bit pixels. Offsets point to (end, mm) pairs."""
    with np.load(path,allow_pickle=False) as archive:
        frames, ticks = archive['depth_mm'], archive['ticks']
        np.testing.assert_array_equal(archive['K'],camera['K'])
    if (frames.dtype!=np.uint16 or frames.shape!=(len(ticks),480,640)
            or ticks.tolist()!=[i for i,s in enumerate(samples) if s['scan'] is not None]):
        raise ValueError(f'Invalid or mistimed D435 frames in {path}')
    offsets = []
    for tick,frame in zip(ticks,frames):
        np.testing.assert_array_equal(frame[np.ix_(camera['vs'],camera['us'])],samples[tick]['z_mm'])
        flat = frame.ravel()
        last = np.r_[np.flatnonzero(flat[1:]!=flat[:-1]),len(flat)-1]
        runs = np.column_stack([last+1,flat[last]]).astype('<u4')
        offsets.append([int(tick),len(binary),len(runs)])
        binary.extend(runs.tobytes())
    return offsets


def validate_split(source):
    """Paired views share one clock, approach, and commanded speed trace."""
    if "drive" in source or "balance" in source:
        from .d435_run import balance_approaches, drive_approaches
        key = "drive" if "drive" in source else "balance"
        specs = source[key]
        (drive_approaches if key=="drive" else balance_approaches)(specs)
        if set(source["scenes"]) != set(specs):
            raise ValueError(f"Mismatched {key} scenes")
    elif "advance" in source:
        from .d435_run import advance_approach
        specs = source["advance"]
        if specs != advance_approach()[1] or set(source["scenes"]) != {"mid"}:
            raise ValueError("Expected the original #3353 approach")
    else:
        specs = source["smooth"] if "smooth" in source else source["split"]
        if set(source["scenes"]) != {"low", "fast"} or set(specs) != {"low", "fast"}:
            raise ValueError("Expected one low and one fast split replay")
    for name, scene in source["scenes"].items():
        case = specs[name]
        commands = []
        for key in ("auto", "wheels"):
            frames = scene["clips"][key]
            if not frames or not np.isclose(frames[0]["q"][0], case["x"], atol=1.e-7, rtol=0.):
                raise ValueError(f"Unmatched start in {name}/{key}")
            commands.append([frame["target"] for frame in frames])
        if commands[0] != commands[1] or not np.isclose(max(commands[0]), case["speed"], atol=1.e-7, rtol=0.):
            raise ValueError(f"Unmatched speed or clock in {name}")


def build(trace, destination):
    source = json.loads(Path(trace).read_text(encoding="utf-8"))
    comparisons = ("split", "smooth", "advance", "balance", "drive")
    if any(k in source for k in comparisons):
        validate_split(source)
    dt, camera = float(source["dt"]), source["camera"]
    d435 = camera.get('name')=='D435'
    model = make_visual_model(d435=d435)
    data = mj.MjData(model)
    meshes, parts, ids, binary = geometry(model)
    body = model_ids(model)
    wheels = list(body.wheel_geoms)
    scenes = {}
    max_scan = 1
    for name in source["scenes"]:
        scene = source["scenes"][name]
        profile = np.asarray(scene["profile"], dtype=float)
        if (dt <= 0 or profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 2
                or not np.all(np.diff(profile[:, 0]) >= -1e-8)):
            raise ValueError(f"Expected a forward terrain profile in {name}")
        clips = {}
        modes = scene["clips"] if source.get("ablation") else ("auto", "wheels")
        for mode in modes:
            samples = scene["clips"][mode]
            if len(samples) < 2:
                raise ValueError(f"Insufficient frames in {name}/{mode}")
            pose_offset = len(binary)
            rows, status = [], []
            scans = bytearray()
            latest = None
            for tick, sample in enumerate(samples):
                q = np.asarray(sample["q"], dtype=float)
                if (q.shape != (model.nq,) or not np.isfinite(q).all()
                        or not np.isclose(np.linalg.norm(q[3:7]), 1.)):
                    raise ValueError(f"Invalid qpos at {name}/{mode}/{tick}")
                data.qpos[:] = q
                mj.mj_fwdPosition(model, data)
                quats = np.empty((len(ids), 4))
                for j, geom_id in enumerate(ids):
                    mj.mju_mat2Quat(quats[j], data.geom_xmat[geom_id])
                poses = np.column_stack([data.geom_xpos[ids], quats[:, [1, 2, 3, 0]]])
                binary.extend(poses.astype("<f4").tobytes())
                wheel_xyz = data.geom_xpos[wheels]
                local_floor = np.interp(wheel_xyz[:, 0], *profile.T)
                clearances = (wheel_xyz[:, 2] - WHEEL_RADIUS - local_floor).reshape(2, 2).min(axis=1)
                if not np.allclose(clearances, [sample["front"], sample["rear"]], rtol=0., atol=1e-5):
                    raise ValueError(f"Wheel clearance mismatch at {name}/{mode}/{tick}")
                if sample.get("scan") is not None and tick % 5 != 0:
                    raise ValueError(f"Unexpected camera time at {name}/{mode}/{tick}")
                axle_x = wheel_xyz[:, 0].reshape(2, 2).mean(axis=1)
                row = [q[0], q[1], *(sample[k] for k in ("v", "target", "front", "rear")),
                       *axle_x, *wheel_xyz.ravel(), q[2], *q[[4, 5, 6, 3]]]
                if any(source.get(k) for k in comparisons[1:]):
                    # Signed body pitch at the pose sample. Peak tilt is the separate 500 Hz audit.
                    rot = data.xmat[body.base_body]
                    row.append(np.rad2deg(np.arctan2(-rot[6], rot[0])))
                rows.append([round(float(v), 7) for v in row])
                if sample.get("scan") is not None:
                    xyz = np.asarray(sample["scan"], dtype="<f4").reshape(-1, 3)
                    if not np.isfinite(xyz).all():
                        raise ValueError(f"Invalid scan at {name}/{mode}/{tick}")
                    latest = [tick, len(scans), len(xyz)]
                    max_scan = max(max_scan, len(xyz))
                    scans.extend(xyz.tobytes())
                status.append([sample["delta"][1], sample["delta"][4], sample["edges"], latest])
            clips[mode] = dict(rows=rows, status=status, pose=pose_offset, points=len(binary))
            binary.extend(scans)
            if d435:
                path = Path(trace).parent/f'{name}-{mode}-depth.npz'
                clips[mode]['depth'] = pack_depth(path,samples,camera,binary)
                clips[mode]['event'] = scene['events'][mode]
        scenes[name] = dict(profile=profile.tolist(), clips=clips)
        # Only the contact audit can associate an onset with an actual riser.
        # The second command need not correspond to the second stair.
        onset_times = {}
        if source.get("timing") and scene.get("rear2_ms"):
            onset_times["rear2"] = scene["rear2_ms"]
        if d435 and source.get("pace"):
            for n in range(1,5):
                onset_times[f"rear{n}"] = {
                    mode:c["event"][f"rear{n}_flex_ms"] for mode,c in clips.items()}
        elif d435 and (source.get("height") or source.get("clearance")):
            onset_times["rear3"] = {mode:c["event"]["rear3_flex_ms"] for mode,c in clips.items()}
        for axle, times in onset_times.items():
            ticks = {}
            for mode in clips:
                ms = times.get(mode)
                if ms is None:
                    ticks[mode] = None
                    continue
                tick = round(ms / (1000 * dt))
                states = clips[mode]["status"]
                if (not 0 <= tick < len(states) or abs(tick*dt*1000-ms) > 1.e-5
                        or states[tick][1] >= -.05 or (tick and states[tick-1][1] < -.05)):
                    raise ValueError(f"Expected {axle} retraction onset at {name}/{mode}/{ms} ms")
                ticks[mode] = tick
            scenes[name][axle] = ticks
    payload = dict(meshes=meshes, parts=parts, dt=dt, scenes=scenes, camera=camera,
                   maxScan=max_scan, timing=bool(source.get("timing")))
    if source.get("ablation"):
        payload["ablation"] = source["ablation"]
    for mode in comparisons:
        if source.get(mode):
            payload[mode] = source[mode]
    if d435:
        for flag in ("randomized", "fast", "height", "clearance", "pace"):
            if source.get(flag):
                payload[flag] = True
    js, license_text = renderer_files()
    html = Path(__file__).with_name("mixed_viewer.html").read_text(encoding="utf-8")
    html = (html.replace("__THREE_LICENSE__", license_text.decode())
            .replace("__THREE_MODULE__", base64.b64encode(js).decode())
            .replace("__D1_META__", json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"))
            .replace("__D1_GZIP__", base64.b64encode(gzip.compress(binary, 5, mtime=0)).decode()))
    if source.get("stalled") and not payload["timing"]:
        html = html.replace("本末科技 D1 · 感知运控","本末科技 D1 · 楼梯卡滞复盘")
    Path(destination).write_text(html, encoding="utf-8")
    print(f"{destination} · {len(meshes)} STL · {len(parts)} parts · {len(scenes)} scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.trace, args.destination)
