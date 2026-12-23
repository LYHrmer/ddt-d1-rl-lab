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


def build(trace, destination):
    source = json.loads(Path(trace).read_text(encoding="utf-8"))
    dt, camera = float(source["dt"]), source["camera"]
    model = make_visual_model()
    data = mj.MjData(model)
    meshes, parts, ids, binary = geometry(model)
    wheels = list(model_ids(model).wheel_geoms)
    scenes = {}
    max_scan = 1
    for name in ("mixed", "stairs"):
        scene = source["scenes"][name]
        profile = np.asarray(scene["profile"], dtype=float)
        if (dt <= 0 or profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 2
                or not np.all(np.diff(profile[:, 0]) >= -1e-8)):
            raise ValueError(f"Expected a forward terrain profile in {name}")
        clips = {}
        for mode in ("auto", "wheels"):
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
        scenes[name] = dict(profile=profile.tolist(), clips=clips)
        # Only the contact audit can associate an onset with an actual riser.
        # The second command need not correspond to the second stair.
        if source.get("timing") and scene.get("rear2_ms"):
            times = scene["rear2_ms"]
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
                    raise ValueError(f"Expected a rear retraction onset at {name}/{mode}/{ms} ms")
                ticks[mode] = tick
            scenes[name]["rear2"] = ticks
    payload = dict(meshes=meshes, parts=parts, dt=dt, scenes=scenes, camera=camera,
                   maxScan=max_scan, timing=bool(source.get("timing")))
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
