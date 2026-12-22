"""Build an offline MuJoCo step replay from logged generalized coordinates."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from d1_gpu_lab.assets import WHEEL_RADIUS, model_ids
from .view3d import geometry, renderer_files
from .visual_model import make_visual_model


def build(trace, destination):
    source = json.loads(Path(trace).read_text(encoding="utf-8"))
    dt, edge, end, height, speed = (float(source[k]) for k in ("dt", "edge", "end", "height", "speed"))
    half_width = float(source.get("half_width", 1.65))
    if not (0 < dt and edge < end and height > 0 and half_width > 0):
        raise ValueError("Invalid time step or terrain dimensions")
    model = make_visual_model()
    data = mj.MjData(model)
    meshes, parts, ids, binary = geometry(model)
    wheels = list(model_ids(model).wheel_geoms)
    clips = {}
    for name in ("p1", "no_legs", "p0"):
        if name == "p0" and name not in source["clips"]:
            continue
        frames = source["clips"][name]
        if len(frames) < 2:
            raise ValueError(f"Expected at least two samples in {name}")
        rows = []
        for sample in frames:
            q = np.asarray(sample["q"], dtype=float)
            if q.shape != (model.nq,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q[3:7]), 1.):
                raise ValueError(f"Invalid qpos in {name} at frame {len(rows)}")
            data.qpos[:] = q
            # Only forward kinematics are needed. No simulation or policy replay.
            mj.mj_fwdPosition(model, data)
            quats = np.empty((len(ids), 4))
            for j, geom_id in enumerate(ids):
                mj.mju_mat2Quat(quats[j], data.geom_xmat[geom_id])
            poses = np.column_stack([data.geom_xpos[ids], quats[:, [1, 2, 3, 0]]])
            binary.extend(poses.astype("<f4").tobytes())
            # The wheel centre and the STL origin need not coincide. Verify
            # the logged heights against the actual collision bodies.
            wheel_xyz = data.geom_xpos[wheels]
            axle_x = wheel_xyz[:, 0].reshape(2, 2).mean(axis=1)
            values = [sample[key] for key in ("v", "target", "front", "rear")]
            axle_height = wheel_xyz[:, 2].reshape(2, 2).mean(axis=1) - WHEEL_RADIUS
            if not np.allclose(axle_height, values[2:], rtol=0., atol=1e-4):
                raise ValueError(f"Wheel height mismatch in {name} at frame {len(rows)}")
            row = [q[0], q[1], *values, *axle_x, *wheel_xyz.ravel()]
            rows.append([round(float(v), 7) for v in row])
        clips[name] = rows

    payload = dict(meshes=meshes, parts=parts, dt=dt, edge=edge, end=end, height=height,
                   speed=speed, halfWidth=half_width, clips=clips)
    js, license_text = renderer_files()
    html = Path(__file__).with_name("step_viewer.html").read_text(encoding="utf-8")
    html = (html.replace("__THREE_LICENSE__", license_text.decode())
            .replace("__THREE_MODULE__", base64.b64encode(js).decode())
            .replace("__D1_META__", json.dumps(payload, allow_nan=False, separators=(",", ":")))
            .replace("__D1_GZIP__", base64.b64encode(gzip.compress(binary, 5, mtime=0)).decode()))
    Path(destination).write_text(html, encoding="utf-8")
    print(f"{destination} · {len(meshes)} STL · {len(parts)} parts · {len(clips)} clips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.trace, args.destination)


if __name__ == "__main__":
    main()
