"""Run the paired r4 flat parking diagnosis at equal total vehicle mass."""

import argparse
import json
import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .assets import TerrainConfig, make_model, model_ids
from .contract_spec import PHYSICS_DT, TORQUE_LIMIT, WHEEL_INDICES
from .eval_hard_cpu import RUBRIC, SCENES, STARTS, session_for
from .eval_robustness_cpu import ACTOR, SEED, Condition, apply_physics, match_reference, score, summarise
from .native_replay import record_replay
from .policy_io import digest, write_json


REFERENCE = Path(__file__).resolve().with_name("results") / "v3_seed42_r4_robustness.json"
MASS_SCALE = 1.15
TRACE_START = round(RUBRIC["cruise_s"][1] / PHYSICS_DT)
PARK_START = round(RUBRIC["rollback_s"][0] / PHYSICS_DT)
PARK_MIDDLE = round(RUBRIC["parking_s"][0] / PHYSICS_DT)
PARK_END = round(RUBRIC["parking_s"][1] / PHYSICS_DT)
ARMS = ("nominal", "mass_+15pct", "base_com_equal_payload")
WHEEL_LABELS = ("fl", "fr", "rl", "rr")
WHEELS = np.asarray(WHEEL_INDICES)
TRACE_COLUMNS = ("physics_step", "command_vx_m_s", "base_x_m", "base_world_vx_m_s", "base_world_vy_m_s",
                 *(f"target_{leg}_rad_s" for leg in WHEEL_LABELS),
                 *(f"measured_{leg}_rad_s" for leg in WHEEL_LABELS),
                 *(f"servo_{leg}_nm" for leg in WHEEL_LABELS))


def trace_summary(trace, row):
    signals = dict(zip(TRACE_COLUMNS, trace.T))
    steps = signals["physics_step"]
    if not np.array_equal(steps, np.arange(TRACE_START, PARK_END + 1)):
        raise ValueError("Expected a contiguous 500 Hz brake and parking trace")
    parking = steps >= PARK_START
    x = signals["base_x_m"][parking]
    rollback = np.maximum.accumulate(x) - x
    cross = steps[parking][rollback > RUBRIC["flat_rollback_limit_m"]]
    middle = int(PARK_MIDDLE - PARK_START)
    early = (steps > PARK_START) & (steps <= PARK_MIDDLE)
    targets = np.column_stack([signals[f"target_{leg}_rad_s"] for leg in WHEEL_LABELS])
    measured = np.column_stack([signals[f"measured_{leg}_rad_s"] for leg in WHEEL_LABELS])
    torque = np.abs(np.column_stack([signals[f"servo_{leg}_nm"] for leg in WHEEL_LABELS]))
    commanded_park = steps > PARK_START
    peak = np.hypot(signals["base_world_vx_m_s"], signals["base_world_vy_m_s"])[steps >= PARK_MIDDLE].max()
    if (not math.isclose(float(rollback.max()), row["parking_rollback_m"], abs_tol=1e-12, rel_tol=0.) or
            not math.isclose(float(peak), row["parking_peak_m_s"], abs_tol=1e-12, rel_tol=0.)):
        raise ValueError("The trace must reproduce the original parking metrics")
    return dict(rollback_at_5p5_m=float(rollback[middle]),
                rollback_limit_first_cross_s=float(cross[0] * PHYSICS_DT) if len(cross) else None,
                max_rollback_time_s=float(steps[parking][rollback.argmax()] * PHYSICS_DT),
                early_parking_world_vx_m_s=float(signals["base_world_vx_m_s"][early].mean()),
                early_parking_mean_wheel_target_rad_s=float(targets[early].mean()),
                early_parking_mean_wheel_measured_rad_s=float(measured[early].mean()),
                max_parking_wheel_servo_nm=float(torque[commanded_park].max()),
                saturated_parking_wheel_samples=int(np.count_nonzero(torque[commanded_park] >= np.asarray(TORQUE_LIMIT)[WHEELS])))


def configure_mass(model, arm):
    base = model_ids(model).base_body
    if arm == "mass_+15pct":
        apply_physics(model, Condition(arm, mass_scale=MASS_SCALE))
    elif arm == "base_com_equal_payload":
        # A concentrated payload at the original COM adds mass with no lever arm.
        # Its rotational inertia is zero in this idealized point-mass case.
        model.body_mass[base] += (MASS_SCALE - 1.) * float(model.body_mass.sum())
        mj.mj_setConst(model, mj.MjData(model))
    return dict(total_mass_kg=float(model.body_mass.sum()), base_mass_kg=float(model.body_mass[base]),
                base_inertia_kg_m2=model.body_inertia[base].tolist(), base_com_m=model.body_ipos[base].tolist())


def evaluate(actor, reference_path, output, trace_path):
    if not os.environ.get("D1_MJCF_DIR") or (mj.__version__, ort.__version__) != ("3.12.0", "1.23.2"):
        raise ValueError("Use verified D1_MJCF_DIR with native MuJoCo 3.12.0 and Python ORT 1.23.2")
    for path in (output, trace_path):
        if path.exists():
            raise FileExistsError(path)
    reference = json.loads(reference_path.read_text())
    actor_sha = digest(actor)
    if (reference["status"] != "COMPLETE" or reference["actor_sha256"] != actor_sha or
            reference["seed"] != SEED or tuple(reference["starts_m"]) != STARTS or reference["rubric"] != RUBRIC):
        raise ValueError("Expected the archived r4 T2 actor, starts and original parking rubric")
    baseline = {
        case["parameters"]["name"]: {row["x_start_m"]: row for row in case["trajectories"] if row["terrain"] == "flat"}
        for case in reference["results"]["T2"]["physics"] if case["parameters"]["name"] in ARMS[:2]
    }
    session, scale = session_for(actor, "ame2_map")
    arms, traces = {}, {}
    for arm in ARMS:
        model = make_model(TerrainConfig("hard_course", seed=SEED, course_anchor=True))
        if model.qpos0.dtype != np.float64 or model.opt.timestep != PHYSICS_DT:
            raise ValueError("Expected native float64 and the original 500 Hz integration")
        mass = configure_mass(model, arm)
        rows, sequences = [], []
        for start in STARTS:
            samples = []

            def observe(step, command_x, delayed, data):
                if step >= TRACE_START:
                    samples.append((step, command_x, data.qpos[0], *data.qvel[:2],
                                    *(delayed[WHEELS] * scale[3]), *data.qvel[6 + WHEELS], *data.ctrl[WHEELS]))

            _, replay = record_replay(model, session, scale, SCENES[0], start, perceptive=True,
                                      capture_frames=False, observe_step=observe)
            row = score(replay, SCENES[0], start)
            if row["initial_state_sha256"] != baseline["nominal"][start]["initial_state_sha256"]:
                raise ValueError(f"Unpaired start in {arm} at {start}")
            if arm in baseline:
                match_reference(row, baseline[arm][start])
            sequence = np.asarray(samples, dtype=np.float64)
            row["trace_summary"] = trace_summary(sequence, row)
            rows.append(row)
            sequences.append(sequence)
        arms[arm] = dict(mass=mass, matched_reference=arm in baseline, summary=summarise(rows), trajectories=rows)
        traces[arm] = np.stack(sequences)
        summary = arms[arm]["summary"]
        print(f"{arm}: {summary['passes']}/{summary['total']} full passes, {summary['safety_passes']} safe",
              flush=True)

    if not math.isclose(arms[ARMS[1]]["mass"]["total_mass_kg"], arms[ARMS[2]]["mass"]["total_mass_kg"],
                        abs_tol=1e-12, rel_tol=0.):
        raise ValueError("The two load arms must have the same total mass")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("xb") as stream:
        np.savez_compressed(stream, **traces)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(status="COMPLETE", seed=SEED, training_updates=0, actor_sha256=actor_sha,
                            reference_sha256=digest(reference_path), starts_m=list(STARTS), rubric=RUBRIC,
                            runtime=reference["runtime"], physics_steps=sum(
                                row["physics_steps"] for arm in arms.values() for row in arm["trajectories"]),
                            payload="point mass at the nominal base COM, with nominal inertia and limb masses",
                            trace=dict(file=trace_path.name, sha256=digest(trace_path), columns=list(TRACE_COLUMNS),
                                       physics_dt_s=PHYSICS_DT, sample="endpoint state and inputs held over the step"),
                            arms=arms))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, default=ACTOR)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.actor, args.reference, args.output, args.trace)
