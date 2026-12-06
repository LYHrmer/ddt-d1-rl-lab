"""Build local readiness receipts from completed measurements, without running training."""
import argparse
import fcntl
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .contract_spec import ACTION_SCALE_PER_LEG, HARD_ACTION_SCALE_PER_LEG
from .policy_io import deployment_schema, digest as sha, write_json


ROOT = Path(__file__).resolve().parent
READY = ROOT/"runs/ready"
SMOKE_BOARD_LIMIT_BYTES = 2_000_000_000
HARD_BOARD_LIMIT_BYTES = 2_500_000_000


def load(path):
    return json.loads(path.read_text())


def implementation_hashes():
    paths = ["contract.py", "contract.schema.json", "physics.py", "road_contact.py", "perception_map.py", "assets/__init__.py",
             "assets/terrain_surface.py", "assets/ramp_edge_regression.json", "assets/ramp_local_edge_regression.json",
             "env/config.py", "env/curriculum.py", "env/rewards.py", "env/vector.py", "train.py", "policy_io.py",
             "export_onnx.py", "eval_native_cpu.py", "guarded_stage.py", "resources.py", "requirements.txt",
             "qualification.py", "phase_a_checks.py", "policy_input.hpp", "tests/policy_ort_fixture.cpp",
             "tests/test_contract.py", "tests/test_perception_map.py", "ame2_contract.schema.json", "contract_spec.py",
             "map_geometry.py", "symmetry.py", "native_io.py", "eval_hard_cpu.py", "tests/test_phase_b.py"]
    return {name: sha(ROOT/name) for name in paths}


def write(name, data):
    READY.mkdir(parents=True, exist_ok=True)
    file = READY/name
    if file.exists() and load(file) == data:
        return
    write_json(file, data)


def refresh_qualification(data):
    READY.mkdir(parents=True, exist_ok=True)
    file = READY/"qualification.json"
    with (READY/".qualification.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if file.exists():
            if load(file) == data:
                return
            previous = sha(file)
            archive = file.with_name(f"qualification-{previous[:16]}.json")
            if not archive.exists():
                archive.hardlink_to(file)
            elif sha(archive) != previous:
                raise ValueError("Previous qualification archive does not match its digest")
        with TemporaryDirectory(prefix=".qualification-", dir=READY) as tmp:
            pending = Path(tmp)/file.name
            write_json(pending, data)
            pending.replace(file)


def measure(bench_files, parity_file, edge_file, sensors_file, fixtures):
    from .bench_gpu import summary

    bench = summary(bench_files)
    if not bench["passed"]:
        raise ValueError("No qualified terrain benchmark within the VRAM and contact limits")
    bench["source_sha256"] = {p.name: sha(p) for p in bench_files}
    parity, edge, sensors = load(parity_file), load(edge_file), load(sensors_file)
    if not (parity.get("passed") and edge["status"] == "PASS" and sensors.get("passed")
            and all(load(path)["status"] == "PASS" for path in fixtures)):
        raise ValueError("Incomplete physics, step-edge, sensor or captured-contact evidence")
    write("parity.json", dict(parity, edge_status=edge["status"], edge_sha256=sha(edge_file),
                              dynamic_sha256=sha(parity_file), sensors_sha256=sha(sensors_file),
                              fixture_sha256={p.name: sha(p) for p in fixtures}))
    write("bench.json", bench)


def complete(smoke):
    reservation = load(smoke/"reservation.json")
    implementation = implementation_hashes()
    gates = {name: sha(READY/f"{name}.json") for name in ("bench", "parity")}
    if (reservation.get("implementation") != implementation or reservation.get("pretraining_gates") != gates):
        raise ValueError("Smoke reservation does not match the current implementation and physics evidence")
    run, worker = load(smoke/"run.json"), load(smoke/"worker.json")
    export, native = load(smoke/"actor.verification.json"), load(smoke/"native_eval.json")
    cfg, bench = load(smoke/"config.json"), load(READY/"bench.json")
    hard = cfg["terrain"] == "hard_course"
    scale = list(HARD_ACTION_SCALE_PER_LEG if hard else ACTION_SCALE_PER_LEG)
    records = [json.loads(line) for line in (smoke/"iterations.jsonl").read_text().splitlines()]
    for row in records:
        rate = row["learning_rate"]
        if not math.isfinite(rate) or rate <= 1e-5 + 1e-12:
            raise ValueError(f"PPO iteration {row['iteration']} reached the adaptive learning-rate floor")
        for metric in ("mean_curriculum_level", "mean_episode_length"):
            if not math.isfinite(row[metric]) or row[metric] < 0.:
                raise ValueError(f"Invalid {metric} in PPO iteration {row['iteration']}")
    physics = [json.loads(line) for line in (smoke/"physics.jsonl").read_text().splitlines()]
    attempt = smoke.name.removeprefix("smoke-")
    guards = [smoke.parent/"guards"/f"{stage}-{attempt}"/"report.json" for stage in ("smoke", "export", "native")]
    smoke_guard, *other_guards = [load(path) for path in guards]
    if any(guard.get("status") != "COMPLETE" for guard in (smoke_guard, *other_guards)):
        raise ValueError("One of the supervised smoke, export or native processes is incomplete")
    if any(smoke_guard["final_memory_events"][name] != 0 for name in ("high", "max", "oom", "oom_kill")):
        raise ValueError("The smoke run encountered a host memory limit event")
    cpp = export.get("cpp_ort") or {}
    rollout_steps = cfg["rsl_rl"]["num_steps_per_env"]
    memory = run["memory"]
    vram_ok = (memory["board_peak_bytes"] < HARD_BOARD_LIMIT_BYTES if hard else
               memory["board_peak_bytes"] - memory["board_start_bytes"] < SMOKE_BOARD_LIMIT_BYTES)
    native_courses = ["flat", "step_110_mm"] if hard else ["flat", "compound"]
    if hard and not (worker["perception"] == "ame2_map" and run["num_envs"] == 512 and worker["iterations"] == 5
                     and cfg["actor_width"] == export["input_width"] == 942 and cfg["critic_width"] == 751
                     and cfg["action_scale_per_leg"] == export["action_scale_per_leg"]
                     == native["runtime"]["action_scale_per_leg"] == scale
                     and cpp.get("sdk_version") == "1.10.0" and export["python_ort_version"] == "1.23.2"
                     and all(not row["overflow"] and not row["nonfinite"] and row["nonfinite_env_resets"] == 0
                             for row in physics)
                     and all(row["exploration_std_min"] >= .20-1e-7 and "symmetry" in row["losses"] for row in records)):
        raise ValueError("Incomplete AME-2 512-world PPO or dual-ORT smoke evidence")
    if not (run["mode"] == "smoke" and run["passed"] and worker["passed"] and run["elapsed_wall_s"] < 120.
            and len(records) == worker["iterations"] == run["iterations_requested"] <= 10
            and worker["iterations"] >= 5 and run["memory"]["within_limit"]
            and vram_ok
            and [row["iteration"] for row in physics] == list(range(len(records)+1))
            and all(row["passed"] and row["rollout_ticks"] == rollout_steps for row in physics[1:])
            and physics[0]["passed"]
            and export["status"] == native["status"] == "PASS" and export["samples"] == 64
            and cpp.get("samples") == 64 and 0 <= cpp["max_abs_error"] < 1e-5
            and 0 <= export["max_abs_error"] < 1e-5
            and export["actor_hidden_dims"] == cfg["actor_options"]["hidden_dims"]
            and export["onnx_sha256"] == native["onnx_sha256"] == sha(smoke/"actor.onnx")
            and worker["checkpoint_sha256"] == export["checkpoint_sha256"] == sha(smoke/"checkpoint.pt")
            and [c["terrain"] for c in native["cases"]] == native_courses
            and all(c["completed"] and c["physics_steps"] == 3000 for c in native["cases"])):
        raise ValueError("Incomplete smoke, mismatched checkpoint/actor, or incomplete native evaluation")
    refresh_qualification(dict(passed=True, max_num_envs=min(run["num_envs"],bench["recommended_num_envs"]),
          deployment_contract_sha256=sha(deployment_schema(worker["perception"])), implementation=implementation,
          mode=worker["perception"],
          terrain=cfg["terrain"], qualified_perception=["blind", "ame2_map"] if hard else ["blind", "perceptive"],
          action_scale_per_leg=scale,
          actor_width=cfg["actor_width"], critic_width=cfg["critic_width"], iterations=worker["iterations"],
          rollout_steps=rollout_steps, actor_hidden_dims=export["actor_hidden_dims"],
          smoke_vram_bytes=run["memory"]["board_peak_bytes"], duration_s=run["elapsed_wall_s"],
          smoke_host_peak_bytes=smoke_guard["peak_group_bytes"],
          local_smoke=str(smoke.resolve()), resource_guards={p.parent.name:sha(p) for p in guards},
          evidence={p.name:sha(p) for p in
          (smoke/"reservation.json", smoke/"run.json", smoke/"physics.jsonl", smoke/"iterations.jsonl",
           smoke/"actor.verification.json", smoke/"native_eval.json", READY/"bench.json", READY/"parity.json")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    measurement = sub.add_parser("physics")
    measurement.add_argument("--bench", nargs=3, type=Path, required=True)
    measurement.add_argument("--parity", type=Path, required=True)
    measurement.add_argument("--edge", type=Path, required=True)
    measurement.add_argument("--sensors", type=Path, required=True)
    measurement.add_argument("--fixtures", nargs=2, type=Path, required=True)
    final = sub.add_parser("complete")
    final.add_argument("smoke", type=Path)
    a = p.parse_args()
    if a.command == "physics":
        measure(a.bench, a.parity, a.edge, a.sensors, a.fixtures)
    else:
        complete(a.smoke)
