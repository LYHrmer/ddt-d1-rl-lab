"""Attach time-aligned ATEC depth samples to the native D1 step replay."""
import argparse
import base64
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import step_view


def _camera_data(source):
    camera = source["camera"]
    cols, rows = len(camera["us"]), len(camera["vs"])
    count = rows * cols
    k = np.asarray(camera["K"], dtype=float)
    if not count or k.shape != (3, 3) or not (k[0, 0] > 0 and k[1, 1] > 0):
        raise ValueError("Invalid camera intrinsics or sampling pattern")
    packets = bytearray()
    streams = {}
    for name, clip in source["clips"].items():
        telemetry = source["telemetry"][name]
        if len(telemetry) != len(clip):
            raise ValueError(f"Telemetry count differs from pose count for {name}")
        stream = []
        latest = None
        for tick, (pose, sample) in enumerate(zip(clip, telemetry)):
            scan = sample.get("scan")
            if scan is not None:
                depth = np.asarray(scan["depth"], dtype="<f4").reshape(count)
                valid = depth > 0
                points = np.zeros((count, 3), dtype="<f4")
                raw = scan["points"]
                if len(raw) != count:
                    raise ValueError(f"Expected {count} row-major 3D points at {name}/{tick}")
                points[valid] = np.asarray([raw[i] for i in np.flatnonzero(valid)], dtype=float).reshape(-1, 3)
                if not np.all(np.isfinite(points)) or not np.all(np.isfinite(depth)) or np.any(depth < 0):
                    raise ValueError(f"Invalid depth packet at {name}/{tick}")
                latest = dict(tick=tick, offset=len(packets), valid=int(valid.sum()))
                packets.extend(points.tobytes())
                packets.extend(depth.tobytes())
            w, x, y, z = pose["q"][3:7]
            distance, height = sample["distance"], sample["height"]
            stream.append(dict(origin=sample["origin"], quat=[x, y, z, w], last=latest,
                               distance=distance, height=height, age=sample["age_ms"],
                               confirmed=sample.get("confirmed", distance is not None and height is not None)))
        streams[name] = stream
    metadata = json.dumps(dict(cam=camera, streams=streams), allow_nan=False,
                          separators=(",", ":")).replace("<", r"\u003c")
    cloud = base64.b64encode(gzip.compress(packets, 4, mtime=0)).decode()
    return metadata, cloud


def build(trace, destination):
    trace, destination = Path(trace), Path(destination)
    metadata, cloud = _camera_data(json.loads(trace.read_text(encoding="utf-8")))
    # Reuse the tested mesh, pose, interpolation, timer and comparison player.
    with TemporaryDirectory(dir=destination.parent) as folder:
        base = Path(folder) / "step.html"
        step_view.build(trace, base)
        html = base.read_text(encoding="utf-8")

    def inject(anchor, replacement):
        nonlocal html
        if html.count(anchor) != 1:
            raise ValueError(f"Unexpected step viewer template at {anchor!r}")
        html = html.replace(anchor, replacement, 1)

    fragment = Path(__file__).with_name("atec_viewer.html").read_text(encoding="utf-8")
    inject('<script type="module">', fragment + '\n<script type="module">')
    inject("const meta=", "const sensor=" + metadata + ";\nconst sensorBytes='" + cloud + "';\nconst meta=")
    inject("let [az,alt,scale,focusZ]=presets.side", """presets.depth=[-1.19,.30,1.32,.29];
 let [az,alt,scale,focusZ]=presets.depth""")
    inject(" function draw(){", """
 const depthView=await window.installDepth({THREE,scene,cam,dt,sensor,sensorBytes,draw,show,
                                         state:()=>({active,time})});
 function draw(){""")
    inject("const extent=Math.max(scale,(alt===0 ? .848 : 1.18)/aspect)*zoom;",
           "const extent=Math.max(scale,(scale===presets.depth[2] ? 2.08 : alt===0 ? .848 : 1.18)/aspect)*zoom;")
    inject("const center=x+.025,", "const center=x+(scale===presets.depth[2] ? .47 : .025),")
    inject("cam.lookAt(center,y,z);renderer.render(scene,cam);",
           "cam.lookAt(center,y,z);depthView.update(active,i,j,w);renderer.render(scene,cam);")
    inject("overlay(rows,i,row);plot(rows,row);", "overlay(rows,i,row);depthView.label();plot(rows,row);")
    inject("chooseClip('p1');choosePose('side');", "chooseClip('p1');choosePose('depth');")
    destination.write_text(html, encoding="utf-8")
    print(f"ATEC RGB-D · {destination} · {destination.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.trace, args.destination)
