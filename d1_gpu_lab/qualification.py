"""Build local readiness receipts from completed measurements, without running training."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
READY = ROOT/"runs/ready"


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_hashes():
    paths = ["contract.py", "contract.schema.json", "physics.py", "road_contact.py", "assets/__init__.py",
             "assets/terrain_surface.py", "assets/ramp_edge_regression.json", "assets/ramp_local_edge_regression.json",
             "env/config.py", "env/curriculum.py", "env/rewards.py", "env/vector.py", "train.py", "policy_io.py",
             "export_onnx.py", "eval_native_cpu.py"]
    return {name: sha(ROOT/name) for name in paths}


def write(name, data):
    READY.mkdir(parents=True, exist_ok=True)
    file = READY/name
    if file.exists() and load(file) == data:
        return
    with file.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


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
    run, worker = load(smoke/"run.json"), load(smoke/"worker.json")
    export, native = load(smoke/"actor.verification.json"), load(smoke/"native_eval.json")
    cfg, bench = load(smoke/"config.json"), load(READY/"bench.json")
    records = [json.loads(line) for line in (smoke/"iterations.jsonl").read_text().splitlines()]
    attempt = smoke.name.removeprefix("smoke-")
    guards = [smoke.parent/"guards"/f"{stage}-{attempt}"/"report.json" for stage in ("smoke", "export", "native")]
    if any(load(path).get("status") != "COMPLETE" for path in guards):
        raise ValueError("One of the supervised smoke, export or native processes is incomplete")
    if not (run["mode"] == "smoke" and run["passed"] and worker["passed"] and run["elapsed_wall_s"] < 120.
            and len(records) == worker["iterations"] == run["iterations_requested"] <= 10
            and worker["iterations"] >= 5 and run["memory"]["board_peak_bytes"] <= 6_500_000_000
            and export["status"] == native["status"] == "PASS" and export["samples"] == 64
            and export["onnx_sha256"] == native["onnx_sha256"] == sha(smoke/"actor.onnx")
            and worker["checkpoint_sha256"] == export["checkpoint_sha256"] == sha(smoke/"checkpoint.pt")
            and [c["terrain"] for c in native["cases"]] == ["flat","compound"]
            and all(c["completed"] and c["physics_steps"] == 3000 for c in native["cases"])):
        raise ValueError("Incomplete smoke, mismatched checkpoint/actor, or incomplete native evaluation")
    write("qualification.json", dict(passed=True, max_num_envs=min(run["num_envs"],bench["recommended_num_envs"]),
          deployment_contract_sha256=sha(ROOT/"contract.schema.json"), implementation=implementation_hashes(),
          mode=worker["perception"],
          actor_width=cfg["actor_width"], critic_width=cfg["critic_width"], iterations=worker["iterations"],
          smoke_vram_bytes=run["memory"]["board_peak_bytes"], duration_s=run["elapsed_wall_s"],
          local_smoke=str(smoke.resolve()), resource_guards={p.parent.name:sha(p) for p in guards},
          evidence={p.name:sha(p) for p in
          (smoke/"run.json",smoke/"actor.verification.json",smoke/"native_eval.json",READY/"bench.json",READY/"parity.json")}))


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
