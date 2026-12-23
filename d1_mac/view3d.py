"""Build a fully local interactive D1 replay from two saved CPU policies."""
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import mujoco as mj
import numpy as np

from .env import D1Flat, HORIZON, ROOT
from .fetch_assets import REV

THREE = {
    "build/three.module.min.js": "3e690ac7d180b0aadf0891bea39eec643e29e2d3e75c99b18689518665f69ba6",
    "LICENSE": "852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d",
}


def renderer_files():
    cache = ROOT / ".mac-cache" / "three"
    cache.mkdir(parents=True, exist_ok=True)
    for path, expected in THREE.items():
        local = cache / ("THREE-LICENSE" if path == "LICENSE" else Path(path).name)
        if local.is_file():
            raw = local.read_bytes()
        else:
            url = "https://cdn.jsdelivr.net/npm/three@0.160.1/" + path
            with urlopen(url, timeout=60) as response:
                raw = response.read(1_000_000)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Three.js 校验失败，未覆盖 {local}")
        if not local.exists():
            local.write_bytes(raw)
        yield raw


def geometry(model):
    """Retain the entire compiled triangle mesh in MuJoCo's local mesh frame."""
    binary = bytearray()
    meshes = []
    for i in range(model.nmesh):
        a, n = int(model.mesh_vertadr[i]), int(model.mesh_vertnum[i])
        b, m = int(model.mesh_faceadr[i]), int(model.mesh_facenum[i])
        verts, faces = model.mesh_vert[a:a+n], model.mesh_face[b:b+m]
        if faces.min() < 0 or faces.max() >= n or not np.isfinite(verts).all():
            raise ValueError("Invalid mesh arrays")
        meshes.append(dict(name=model.mesh(i).name, vertices=n, triangles=m))
        binary.extend(verts.astype("<f4", copy=False).tobytes())
        binary.extend(faces.astype("<u4", copy=False).tobytes())

    ids = np.where((model.geom_group == 2) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH))[0]
    parts = [dict(mesh=int(model.geom_dataid[i]), body=model.body(model.geom_bodyid[i]).name,
                  color=model.geom_rgba[i, :3].tolist()) for i in ids]
    vendor = [p for p in parts if p["body"] not in ("d435", "d435_adapter")]
    if len(vendor) != 22 or len(set(p["mesh"] for p in vendor)) != 11:
        raise ValueError("Expected all 22 D1 visual instances from 11 factory meshes")
    return meshes, parts, ids, binary


def replay_samples(run, stage, summary):
    """Reconstruct the full 3-D poses, never infer depth from the 2-D preview."""
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mac-cache"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    policy = PPO.load(run / (stage + ".zip"), device="cpu")
    env = D1Flat()
    speed = summary["replay_target_m_s"]
    expected = next(r for r in summary[stage]["trials"] if r["target_m_s"] == speed)
    obs, _ = env.reset(seed=123, options={"speed": speed})
    frames = [(env.data.qpos.copy(), 0., env.target)]
    for _ in range(HORIZON):
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        frames.append((env.data.qpos.copy(), info["vx"], info["target"]))
        if term or trunc:
            break
    env.close()
    if len(frames) != HORIZON + 1 or term:
        raise ValueError(f"{stage} 回放提前终止")
    mae = np.mean([abs(v - target) for _, v, target in frames[1:]])
    if not np.allclose([frames[-1][0][0], mae], [expected["distance_m"], expected["mae_m_s"]],
                       atol=1e-7, rtol=1e-6):
        raise ValueError(f"{stage} 仿真与训练记录不一致，未生成回放")
    return frames


def build(run, destination=None):
    from .visual_model import make_visual_model
    from .env import POLICY_DT

    run = Path(run)
    destination = Path(destination) if destination else run / "replay3d.html"
    summary = json.loads((run / "summary.json").read_text())
    model = make_visual_model()
    data = mj.MjData(model)
    meshes, parts, ids, binary = geometry(model)
    clips = {}
    for stage in ("before", "after"):
        rows = []
        for qpos, vx, target in replay_samples(run, stage, summary):
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            # mj_forward includes the STL compiler's centering and principal-axis rotation.
            quats = np.empty((len(ids), 4))
            for j, geom_id in enumerate(ids):
                mj.mju_mat2Quat(quats[j], data.geom_xmat[geom_id])
            poses = np.column_stack([data.geom_xpos[ids], quats[:, [1, 2, 3, 0]]])
            binary.extend(poses.astype("<f4").tobytes())
            rows.append([round(float(v), 7) for v in (qpos[0], vx, target)])
        clips[stage] = rows

    js, license_text = renderer_files()
    payload = dict(meshes=meshes, parts=parts, dt=POLICY_DT, clips=clips, rev=REV,
                   seed=summary["seed"], speed=summary["replay_target_m_s"])
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    html = (html.replace("__THREE_LICENSE__", license_text.decode())
            .replace("__THREE_MODULE__", base64.b64encode(js).decode())
            .replace("__D1_META__", json.dumps(payload, allow_nan=False, separators=(",", ":")))
            .replace("__D1_GZIP__", base64.b64encode(gzip.compress(binary, 5, mtime=0)).decode()))
    destination.write_text(html, encoding="utf-8")
    print(f"{destination}  |  {len(meshes)} STL, {len(parts)} parts, "
          f"{sum(meshes[p['mesh']]['triangles'] for p in parts):,} triangles, "
          f"{destination.stat().st_size / 1e6:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", default="mac_runs/m5-seed42", type=Path,
                        help="Trusted local directory with before.zip, after.zip and summary.json")
    args = parser.parse_args()
    build(args.run)


if __name__ == "__main__":
    main()
