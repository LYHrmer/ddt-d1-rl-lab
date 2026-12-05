"""Run one local GPU qualification stage in its own monitored systemd user unit."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"d1_gpu_lab/runs"
PHASE_A_STAGES = ("phase-a1", "phase-a2", "phase-a3", "phase-a4")
STAGES = ("bench256", "bench512", "bench1024", "parity", "edge", "sensors", "response", "contact", "localcontact", "fieldcontact", "fixture", "localfixture", "origin", "warmup", "smoke", "export", "native", "formal", *PHASE_A_STAGES)
MEMORY_HIGH_GIB, MEMORY_MAX_GIB = 4, 6


def run_supervisor(guard, args):
    """Use the existing supervisor with D1's systemd limits as its expected controls."""
    guard = guard.resolve()
    legacy = guard.with_name("resource_guard42.py")
    if guard.parent.name == "scripts" and legacy.is_file():
        sys.path.insert(0, str(guard.parents[1]))
        from scripts import resource_guard42

        if Path(resource_guard42.__file__).resolve() != legacy:
            raise RuntimeError("Unexpected source for the cgroup memory validator")
        resource_guard42.HIGH_BYTES = MEMORY_HIGH_GIB << 30
        resource_guard42.MAX_BYTES = MEMORY_MAX_GIB << 30
    sys.argv = [str(guard), *args]
    runpy.run_path(str(guard), run_name="__main__")


def launch(stage, attempt, *, seed=None, perception=None, iterations=None, num_envs=None):
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,22}", attempt) is None:
        raise ValueError("Expected a unique short alphanumeric attempt identifier")
    phase_a = stage in PHASE_A_STAGES
    gate = stage.removeprefix("phase-")
    run_name = f"phase-a-v3-{attempt}-{gate}" if phase_a else f"{stage}-{attempt}"
    unit = f"d1-{run_name}" if phase_a else f"d1-gpu-v2-{run_name}"
    scope = f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}.service"
    guard = Path(os.environ.get("D1_PRESSURE_SUPERVISOR", str(Path.home()/"wheel-legged-control-lab/scripts/run_pressure83.py")))
    if not guard.is_file():
        raise FileNotFoundError("Set D1_PRESSURE_SUPERVISOR to the workstation's pressure supervisor")
    exe = str(ROOT/".venv_gpu/bin/python")
    ready = RUNS/"ready/qualification.json"
    if stage in ("warmup", "smoke") and num_envs is None and ready.is_file():
        num_envs = int(json.loads(ready.read_text())["max_num_envs"])
    if num_envs is not None and (stage not in ("warmup", "smoke") or num_envs < 1):
        raise ValueError("--num-envs is a positive count for warmup or bounded smoke")
    timeout = "1200"
    if phase_a:
        if any(value is not None for value in (seed, perception, iterations)):
            raise ValueError("Phase A runs fixed diagnostics")
        if "D1_MJCF_DIR" not in os.environ:
            raise ValueError("Phase A requires an explicit D1_MJCF_DIR for verified vendor assets")
        timeout = "300"
        cmd = [exe, "-B", "-m", "d1_gpu_lab.phase_a_checks", gate,
               "--output", str(RUNS/"checks"/f"phase_a_v3_{attempt}_{gate}.json")]
    elif stage == "formal":
        if seed is None or perception is None or iterations is None or iterations < 1:
            raise ValueError("Specify --seed, --perception and --iterations for formal training")
        timeout = "3600"  # Maximum admitted by this workstation's pressure supervisor.
        cmd = [exe, "-B", "-m", "d1_gpu_lab.train", "--formal", "--iterations", str(iterations),
               "--seed", str(seed), "--perception", perception, "--terrain", "mixed",
               "--output", str(RUNS/f"formal-{attempt}")]
    elif any(value is not None for value in (seed, perception, iterations)):
        raise ValueError("Training parameters apply only to the formal stage")
    elif stage.startswith("bench"):
        n = stage.removeprefix("bench")
        cmd = [exe, "-B", "-m", "d1_gpu_lab.bench_gpu", "--num-envs", n,
               "--output", str(RUNS/"sizes"/f"{n}-{attempt}.json")]
    elif stage == "origin":
        cmd = [exe, "-B", "-m", "d1_gpu_lab.diagnose_contact", "--translate-pose", str(RUNS/"checks/contact-a.json"),
               "--output", str(RUNS/"checks"/f"origin-{attempt}.json")]
    elif stage in ("localcontact", "fieldcontact"):
        cmd = [exe, "-B", "-m", "d1_gpu_lab.diagnose_contact", "--local-course",
               "--surface-model", "panels" if stage == "localcontact" else "heightfield",
               "--output", str(RUNS/"checks"/f"{stage}-{attempt}.json")]
    elif stage in ("fixture", "localfixture"):
        flag = "--regression-local" if stage == "localfixture" else "--regression"
        cmd = [exe, "-B", "-m", "d1_gpu_lab.diagnose_contact", flag,
               "--output", str(RUNS/"checks"/f"{stage}-{attempt}.json")]
    elif stage in ("parity", "edge", "sensors", "response", "contact"):
        module = {"parity":"check_parity", "edge":"check_step_edge", "sensors":"check_sensors", "response":"check_surface_response", "contact":"diagnose_contact"}[stage]
        cmd = [exe,"-B","-m",f"d1_gpu_lab.{module}","--output",str(RUNS/"checks"/f"{stage}-{attempt}.json")]
    elif stage == "warmup":
        cmd = [exe, "-B", "-m", "d1_gpu_lab.warmup", "--output", str(RUNS/"checks"/f"warmup-{attempt}.json")]
        if num_envs is not None:
            cmd.extend(["--num-envs", str(num_envs)])
    elif stage == "smoke":
        cmd = [exe, "-B","-m","d1_gpu_lab.train","--smoke","--iterations","5","--terrain","mixed","--perception",
               "perceptive","--seed","42","--output",str(RUNS/f"smoke-{attempt}")]
        if num_envs is not None:
            cmd.extend(["--num-envs", str(num_envs)])
    else:
        folder = RUNS/f"smoke-{attempt}"
        if stage == "export":
            cmd = [exe, "-B","-m","d1_gpu_lab.export_onnx","--checkpoint",str(folder/"checkpoint.pt"),
                   "--output",str(folder/"actor.onnx")]
            cpp = Path.home()/"ddt_ros2_ws/downloads/onnxruntime-linux-x64-1.10.0"
            if cpp.is_dir():
                cmd += ["--cpp-sdk",str(cpp)]
        else:
            # The deployment bridge also checks the workstation's native MuJoCo 3.12 installation.
            cmd = ["/usr/bin/python3","-B","-m","d1_gpu_lab.eval_native_cpu","--actor",str(folder/"actor.onnx"),
                   "--output",str(folder/"native_eval.json")]
    logs = RUNS/"guards"/run_name
    logs.parent.mkdir(parents=True, exist_ok=True)
    with (logs.parent/".serial").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if logs.exists():
            raise FileExistsError(logs)
        thread_names = ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","LP_NUM_THREADS")
        vendor_env = ["--setenv=D1_MJCF_DIR="+os.environ["D1_MJCF_DIR"]] if phase_a else []
        args = ["systemd-run","--user","--wait","--collect","--pipe","--slice=app.slice","--unit="+unit,
                "-p","Nice=10","-p","CPUWeight=25","-p","OOMPolicy=kill","-p",f"MemoryHigh={MEMORY_HIGH_GIB}G",
                "-p",f"MemoryMax={MEMORY_MAX_GIB}G","-p","MemorySwapMax=0","--working-directory="+str(ROOT),
                *["--setenv="+key+"=1" for key in thread_names],"--setenv=CUDA_VISIBLE_DEVICES=0",
                "--setenv=PYTHONDONTWRITEBYTECODE=1","--setenv=PYTHONUNBUFFERED=1","--setenv=MUJOCO_GL=disable",
                "--setenv=WANDB_MODE=disabled","--setenv=MALLOC_ARENA_MAX=1", *vendor_env,
                "/usr/bin/python3","-B","-m","d1_gpu_lab.guarded_stage","--supervise",str(guard),"--scope",scope,
                "--output",str(logs),"--timeout",timeout,"--",*cmd]
        return subprocess.run(args).returncode


if __name__ == "__main__":
    if sys.argv[1:2] == ["--supervise"]:
        run_supervisor(Path(sys.argv[2]), sys.argv[3:])
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("attempt")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--perception", choices=("blind", "perceptive"))
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num-envs", type=int)
    args = parser.parse_args()
    sys.exit(launch(args.stage, args.attempt, seed=args.seed, perception=args.perception, iterations=args.iterations,
                    num_envs=args.num_envs))
