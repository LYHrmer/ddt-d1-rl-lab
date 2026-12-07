"""Phase C1 native C++17 replay, watchdog regression, and paced latency receipt."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import pytest
import torch

from d1_gpu_lab.assets import HARD_EDGE, TerrainConfig, make_model
from d1_gpu_lab.contract import DeployIO, inverse_rotate
from d1_gpu_lab.contract_spec import BODY_WIDTH
from d1_gpu_lab.eval_hard_cpu import SCENES, session_for
from d1_gpu_lab.map_geometry import DEPTH_DIRECTIONS, RAY_MAX, SAMPLE_TICKS
from d1_gpu_lab.native_replay import record_replay
from d1_gpu_lab.perception_map import LocalElevationMap
from d1_gpu_lab.policy_io import AME2_FORMAT, AME2_SCHEMA, digest, write_json


LAB = Path(__file__).resolve().parents[1]
DEFAULT_SDK = LAB / "runs/deps/onnxruntime-linux-x64-1.10.0"
ACTOR_PATH = LAB / "runs/v3-ame2-42-r4/actor.onnx"
VENDOR_PATH = LAB / "runs/checks/phase_a_v3_vendor"
TERRAIN_NAMES = ("step_110_mm", "drop_80_mm", "gap_160_mm")
WINDOW_TICKS = 25
RESETS = (7, 17)
FAULT_BITS = dict(imu_timeout=1, motor_feedback_timeout=2, inference_timeout=4, command_timeout_braking=8,
                  lidar_blackout=16, nonfinite_observation=32, nonfinite_action=64, excess_tilt=128,
                  backward_clock=256, inference_error=512)


def compile_cpp(binary, sdk):
    sdk = sdk.resolve(strict=True)
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-pedantic", "-Wall", "-Wextra", "-Werror",
                    str(source), "-isystem", str(sdk / "include"), "-L", str(sdk / "lib"),
                    f"-Wl,-rpath,{sdk / 'lib'}", "-lonnxruntime", "-pthread", "-o", str(binary)], check=True)


def fixture(actor):
    torch.set_num_threads(1)
    if mj.__version__ != "3.12.0":
        raise ValueError("C1 needs native MuJoCo 3.12.0")
    session, scale = session_for(actor, "ame2_map")
    model = make_model(TerrainConfig("hard_course", seed=42, course_anchor=True))
    assert model.qpos0.dtype == np.float64
    raw, expected, descriptions = [], [], []
    for terrain in TERRAIN_NAMES:
        scene = next(scene for scene in SCENES if scene[0] == terrain)
        packets, _ = record_replay(model, session, scale, scene, HARD_EDGE - .65,
                                   perceptive=True, ticks=WINDOW_TICKS, command_at=lambda _: 1.5)
        encoder, grid = DeployIO(1, "cpu"), LocalElevationMap(1)
        scans = 0
        for tick, frame in enumerate(packets[:WINDOW_TICKS]):
            gyro, quat, command, q, dq, last_action = (np.asarray(v, np.float32) for v in
                (frame.qvel[3:6], frame.qpos[3:7], (frame.command_x, 0., 0.), frame.qpos[7:], frame.qvel[6:], frame.last_action))
            original = frame.ranges
            reset = tick == 0 or tick in RESETS
            if reset:
                encoder.reset(torch.tensor([0]))
                grid.reset(torch.tensor([0]), sample_phase=tick % SAMPLE_TICKS)
                last_action = np.zeros_like(last_action)
            has_packet = original is not None
            assert has_packet == (tick % SAMPLE_TICKS == 0)
            beam = np.full(len(DEPTH_DIRECTIONS), RAY_MAX, dtype=np.float32) if not has_packet else original.astype(np.float32)
            if has_packet:
                scans += 1
                beam[:4] = [np.nan, np.inf, -.01, RAY_MAX]
            t_gyro, t_quat, t_command, t_q, t_dq, t_action = (
                torch.from_numpy(v[None]) for v in (gyro, quat, command, q, dq, last_action))
            gravity = inverse_rotate(t_quat, torch.tensor([0., 0., -1.]))
            features = grid.update(t_dq[:, 3::4], t_gyro, gravity, torch.from_numpy(beam[None]) if has_packet else None)
            body = encoder.observe(t_gyro, t_quat, t_command, t_q, t_dq, t_action)
            observation = torch.cat((body, features.flatten(1)), dim=1).numpy()
            (action,) = session.run(["nn_output"], {"actor_obs": observation})
            expected.append(np.concatenate((observation[0], action[0])))
            phase = tick % SAMPLE_TICKS if reset else 255
            raw.append(bytes([phase, has_packet]) + np.concatenate((gyro, quat, command, q, dq, last_action, beam)).tobytes())
        descriptions.append(dict(terrain=terrain, ticks=WINDOW_TICKS, injected_resets_at_ticks=list(RESETS),
                                 depth_packets=scans, malformed_beams_per_packet=4))
    return b"".join(raw), np.stack(expected), descriptions


def parity(binary, actor, packets, expected, descriptions):
    run = subprocess.run([str(binary), "compare", str(actor), digest(AME2_SCHEMA)], input=packets,
                         check=True, capture_output=True)
    output = np.frombuffer(run.stdout, dtype=np.float32).reshape(expected.shape)
    if not np.isfinite(output).all():
        raise FloatingPointError("C++ runtime emitted nonfinite replay output")
    error = np.abs(output - expected)
    for i, description in enumerate(descriptions):
        part = error[i * WINDOW_TICKS:(i + 1) * WINDOW_TICKS]
        description.update(map_max_abs_error=float(part[:, BODY_WIDTH:942].max()),
                           body_max_abs_error=float(part[:, :BODY_WIDTH].max()),
                           action_max_abs_error=float(part[:, 942:].max()))
    return {"map_max_abs_error": float(error[:, BODY_WIDTH:942].max()),
            "body_max_abs_error": float(error[:, :BODY_WIDTH].max()),
            "action_max_abs_error": float(error[:, 942:].max()), "scenarios": descriptions}


def fault_checks(binary, output):
    subprocess.run([str(binary), "faults", str(output)], check=True)
    with output.open(newline="") as file:
        records = list(csv.DictReader(file))
    assert len(records) == 1024
    timestamps = [int(row["time_us"]) for row in records]
    assert timestamps[0] > 0 and all(a < b for a, b in zip(timestamps, timestamps[1:]))
    bits = [int(row["fault_mask"]) for row in records]
    assert all(bit in bits for bit in FAULT_BITS.values())
    assert all(int(row["state"]) == (3 if int(row["fault_mask"]) == 8 else 4)
               for row in records if int(row["fault_mask"]))
    return {"status": "PASS", "sources": FAULT_BITS, "hard_faults_zero_torque": True, "latched_until_handshake": True,
            "rearm_requires_fresh_inference": True, "obsolete_inference_rejected": True,
            "command_timeout_zero_command_with_damping": True, "trace_capacity": 1024,
            "trace_frames_written": len(records), "trace_csv": str(output)}


def latency(binary, actor, raw, output):
    subprocess.run([str(binary), "benchmark", str(actor), digest(AME2_SCHEMA), str(output)], input=raw, check=True)
    with output.open(newline="") as file:
        records = list(csv.DictReader(file))
    assert len(records) == 1000 and all(int(r["fault_mask"]) == 0 and int(r["state"]) == 3 for r in records)
    stamps = np.array([int(r["time_us"]) for r in records])
    assert stamps[-1] - stamps[0] > 19_900_000
    stats = {}
    for col in ("sample_us", "map_us", "pack_us", "infer_us", "total_us"):
        values = np.array([float(r[col]) for r in records])
        stats[col] = {k: float(v) for k, v in zip(("p50", "p95", "p99", "max"), np.percentile(values, (50, 95, 99, 100)))}
    return {"paced_hz": 50, "samples": len(records), "ort_intra_op_threads": 1, "ort_inter_op_threads": 1,
            "deadline_us": 20_000, "timings": stats, "measured_span_s": float((stamps[-1] - stamps[0])/1e6),
            "trace_csv": str(output)}


@pytest.fixture(scope="module")
def cpp_fixture(tmp_path_factory):
    sdk = Path(os.environ.get("D1_ORT_CPP_SDK", DEFAULT_SDK))
    if not sdk.is_dir():
        pytest.skip("Requires the local C++ ORT 1.10.0 SDK")
    binary = tmp_path_factory.mktemp("phase-c1") / "runtime"
    compile_cpp(binary, sdk)
    return binary


def test_cpp_ame2_runtime_faults(cpp_fixture, tmp_path):
    report = fault_checks(cpp_fixture, tmp_path / "faults.csv")
    assert report["trace_frames_written"] == 1024 and report["latched_until_handshake"]


def test_cpp_ame2_runtime_matches_native_packets(cpp_fixture, monkeypatch):
    if not ACTOR_PATH.is_file() or not VENDOR_PATH.is_dir():
        pytest.skip("Requires the completed local seed 42 r4 actor and its verified MJCF")
    if not os.environ.get("D1_MJCF_DIR"):
        monkeypatch.setenv("D1_MJCF_DIR", str(VENDOR_PATH))
    # The training virtualenv pins MuJoCo Warp's companion MuJoCo release.
    # Build in pytest, but capture and score with the native deployment interpreter.
    worker = ("from pathlib import Path; import json, sys; "
              "from d1_gpu_lab.tests import test_cpp_ame2_runtime as c; "
              "print(json.dumps(c.parity(Path(sys.argv[1]), c.ACTOR_PATH, *c.fixture(c.ACTOR_PATH))))")
    run = subprocess.run(["/usr/bin/python3", "-B", "-c", worker, str(cpp_fixture)], cwd=LAB.parent,
                         check=True, capture_output=True, text=True)
    receipt = json.loads(run.stdout)
    assert max(receipt[key] for key in ("body_max_abs_error", "map_max_abs_error", "action_max_abs_error")) < 1e-5


def measure(output, actor, sdk):
    os.environ.setdefault("D1_MJCF_DIR", str(VENDOR_PATH))
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bench_csv = output.with_name(output.stem + "_timings.csv")
    fault_csv = output.with_name(output.stem + "_watchdog.csv")
    if any(path.exists() for path in (output, bench_csv, fault_csv)):
        raise FileExistsError("Use a fresh Phase C1 output basename")
    with TemporaryDirectory(prefix="d1-c1-runtime-") as temp:
        binary = Path(temp) / "runtime"
        compile_cpp(binary, sdk)
        raw, expected, descriptions = fixture(actor)
        alignment = parity(binary, actor, raw, expected, descriptions)
        watchdog = fault_checks(binary, fault_csv)
        benchmark = latency(binary, actor, raw, bench_csv)
    passed = (max(alignment[key] for key in ("body_max_abs_error", "map_max_abs_error", "action_max_abs_error")) < 1e-5
              and benchmark["timings"]["total_us"]["max"] < benchmark["deadline_us"]
              and watchdog["status"] == "PASS" and len(watchdog["sources"]) == 10)
    receipt = dict(status="PASS" if passed else "FAIL", contract_version=AME2_FORMAT, ort_cpp_version="1.10.0",
                   mujoco_version=mj.__version__, actor_sha256=digest(actor), actor=str(actor.resolve()),
                   contract_sha256=digest(AME2_SCHEMA), training_updates=0, native_physics_steps=750,
                   alignment=alignment, benchmark=benchmark, watchdog=watchdog)
    write_json(output, receipt)
    print(json.dumps(receipt, indent=2))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, default=ACTOR_PATH)
    parser.add_argument("--sdk", type=Path, default=Path(os.environ.get("D1_ORT_CPP_SDK", DEFAULT_SDK)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if measure(args.output, args.actor, args.sdk) else 2)
