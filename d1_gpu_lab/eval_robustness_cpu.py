"""Deterministic native MuJoCo stress sweeps of a verified AME-2 ONNX actor."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .assets import ROBOT_SHA, SCENE_SHA, TerrainConfig, make_model, model_ids
from .contract_spec import PHYSICS_DT, POLICY_DT
from .eval_hard_cpu import RUBRIC, SCENES, STARTS, session_for, wilson
from .map_geometry import DELAY_TICKS, DEPTH_DIRECTIONS, DEPTH_YAW_DEG, RAY_MAX, RAY_MIN
from .native_replay import record_replay
from .policy_io import digest, write_json


LAB = Path(__file__).resolve().parent
ACTOR = LAB / "runs/v3-ame2-42-r4/actor.onnx"
REFERENCE = LAB / "results/v3_seed42_hard_eval_r4.json"
SEED = 42
NOISE_SEED = 42004
PUSH_START_S, PUSH_DURATION_S = 2., .20
PUSH_START = round(PUSH_START_S / PHYSICS_DT)
PUSH_END = PUSH_START + round(PUSH_DURATION_S / PHYSICS_DT)
NO_FORCE = (0., 0., 0.)
BEAMS = len(DEPTH_DIRECTIONS)
# Sort the fixed body-frame fan from the boresight outward. The resulting masks are nested.
BEAM_ORDER = np.argsort(np.tile(np.abs(DEPTH_YAW_DEG), BEAMS // len(DEPTH_YAW_DEG)), kind="stable")


@dataclass(frozen=True)
class Condition:
    name: str
    mass_scale: float = 1.
    friction: float | None = None
    torque_scale: float = 1.
    force_n: tuple[float, float, float] = NO_FORCE
    extra_delay_ticks: int = 0
    occlusion_fraction: float = 0.
    range_sigma_m: float = 0.


PROTOCOL = {
    "T2": (("flat", "step_110_mm", "step_140_mm", "stairs_2x80_mm", "gap_160_mm"), {
        "physics": (Condition("nominal"),
                    Condition("mass_-15pct", mass_scale=.85), Condition("mass_+15pct", mass_scale=1.15),
                    Condition("friction_0.45", friction=.45), Condition("friction_1.20", friction=1.20),
                    Condition("torque_0.85", torque_scale=.85)),
    }),
    "T3": (("flat", "step_110_mm"), {
        "push": tuple(Condition(f"lateral_{force:+d}_N", force_n=(0., force, 0.))
                      for force in (-40, 40, -60, 60))
                + (Condition("longitudinal_-50_N", force_n=(-50., 0., 0.)),),
    }),
    "T4": (tuple(scene[0] for scene in SCENES if scene[0] != "flat"), {
        "latency": tuple(Condition(f"delay_+{ms}_ms", extra_delay_ticks=round(ms / (1000 * POLICY_DT)))
                         for ms in (0, 40, 80)),
        "occlusion": tuple(Condition(f"occlusion_{pct}pct", occlusion_fraction=pct / 100)
                           for pct in (0, 25, 50, 75, 100)),
        "noise": tuple(Condition(f"noise_{mm}_mm", range_sigma_m=mm / 1000) for mm in (0, 15, 30)),
    }),
}


def apply_physics(model, condition):
    ids = model_ids(model)
    if condition.mass_scale != 1.:
        moving = model.body_mass > 0.
        model.body_mass[moving] *= condition.mass_scale
        model.body_inertia[moving] *= condition.mass_scale
        mj.mj_setConst(model, mj.MjData(model))
    if condition.friction is not None:
        model.geom_friction[list(ids.terrain_geoms + ids.wheel_geoms), 0] = condition.friction


def pulse_force(step, force_n):
    return force_n if PUSH_START <= step < PUSH_END else NO_FORCE


def masked_beams(fraction):
    count = math.floor(fraction * BEAMS + .5)
    return BEAM_ORDER[:count]


def range_transform(condition, scene_index, start_index):
    mask = masked_beams(condition.occlusion_fraction)
    sigma = condition.range_sigma_m
    if not len(mask) and not sigma:
        return None
    rng = np.random.default_rng(np.random.SeedSequence((NOISE_SEED, scene_index, start_index)))

    def perturb(ranges):
        packet = ranges.copy()
        if sigma:
            valid = (packet >= RAY_MIN) & (packet < RAY_MAX)
            noise = rng.standard_normal(BEAMS) * sigma
            packet[valid] += noise[valid]
            packet[(packet < RAY_MIN) | (packet >= RAY_MAX)] = RAY_MAX
        packet[mask] = RAY_MAX
        return packet

    return perturb


def score(row, scene, start):
    name, lane, _, _ = scene
    safe = (row["completed"] and row["warnings"] == 0 and row["nonwheel_contact_steps"] == 0
            and not row["fallen"] and row["max_abs_y_m"] <= RUBRIC["lane_half_width_limit_m"])
    wheels = row["wheels_far_side"]
    if name == "flat":
        peak, rollback = row["parking_peak_m_s"], row["parking_rollback_m"]
        parked = (peak is not None and rollback is not None and peak <= RUBRIC["flat_parking_peak_limit_m_s"]
                  and rollback <= RUBRIC["flat_rollback_limit_m"])
        passed = safe and parked and row["cruise_mean_m_s"] >= RUBRIC["flat_cruise_min_m_s"]
    else:
        row["parking_peak_m_s"] = row["parking_rollback_m"] = parked = None
        passed = safe and all(wheels)
    return dict(row, terrain=name, lane=lane, x_start_m=start, passed=passed, safe=safe,
                flat_parking_pass=parked, four_wheels_pass=all(wheels) if wheels is not None else None)


def summarise(rows):
    n, passed = len(rows), sum(row["passed"] for row in rows)
    return dict(passes=passed, total=n, pass_rate=passed / n, wilson95=wilson(passed, n),
                safety_passes=sum(row["safe"] for row in rows),
                flat_parking_passes=sum(row["flat_parking_pass"] is True for row in rows),
                flat_trials=sum(row["terrain"] == "flat" for row in rows),
                nonwheel_contact_steps=sum(row["nonwheel_contact_steps"] for row in rows),
                nonwheel_contact_trials=sum(row["nonwheel_contact_steps"] > 0 for row in rows),
                falls=sum(row["fallen"] for row in rows), incomplete=sum(not row["completed"] for row in rows),
                native_warnings=sum(row["warnings"] for row in rows),
                max_abs_y_m=max(row["max_abs_y_m"] for row in rows))


def match_reference(row, archived):
    keys = ("passed", "initial_state_sha256", "physics_steps", "warnings", "fallen", "nonwheel_contact_steps",
            "wheels_far_side", "cruise_mean_m_s", "max_abs_y_m", "parking_peak_m_s", "parking_rollback_m",
            "net_forward_m", "lidar_valid_beams", "map_max_observed_cells")
    for key in keys:
        actual, expected = row[key], archived[key]
        if not (math.isclose(actual, expected, rel_tol=0., abs_tol=1e-9) if isinstance(expected, float)
                else actual == expected):
            raise ValueError(f"Reference replay mismatch for {row['terrain']} at {row['x_start_m']}: {key}")


def run_condition(model, session, scale, condition, terrains, reference):
    apply_physics(model, condition)
    force_at = None
    if condition.force_n != NO_FORCE:
        def force_at(step):
            return pulse_force(step, condition.force_n)

    reference_arm = None
    if condition == Condition(condition.name):
        reference_arm = "ame2_map"
    elif condition.occlusion_fraction == 1.:
        reference_arm = "blackout"
    by_scene = {name: [] for name in terrains}
    for si, scene in enumerate(SCENES):
        if scene[0] not in by_scene:
            continue
        for xi, start in enumerate(STARTS):
            _, result = record_replay(model, session, scale, scene, start, perceptive=True, capture_frames=False,
                                      extra_delay_ticks=condition.extra_delay_ticks, torque_scale=condition.torque_scale,
                                      transform_ranges=range_transform(condition, si, xi), force_at=force_at)
            row = score(result, scene, start)
            key = (scene[0], start)
            if row["initial_state_sha256"] != reference["ame2_map"][key]["initial_state_sha256"]:
                raise ValueError(f"Stress sweep changed paired initial state: {condition.name}, {key}")
            if reference_arm is not None:
                match_reference(row, reference[reference_arm][key])
            by_scene[scene[0]].append(row)
    rows = [row for terrain_rows in by_scene.values() for row in terrain_rows]
    mask = masked_beams(condition.occlusion_fraction)
    parameters = asdict(condition)
    parameters.update(total_delay_ms=round(1000 * POLICY_DT * (DELAY_TICKS + condition.extra_delay_ticks)),
                      masked_beams=mask.tolist(), actual_occlusion_fraction=len(mask) / BEAMS,
                      robot_mass_kg=float(model.body_mass.sum()))
    return dict(parameters=parameters, summary=summarise(rows), matched_reference_arm=reference_arm,
                scenarios={name: summarise(terrain_rows) for name, terrain_rows in by_scene.items()}, trajectories=rows)


def evaluate(actor, reference_path, output):
    if not os.environ.get("D1_MJCF_DIR"):
        raise ValueError("Set D1_MJCF_DIR to the verified vendor assets")
    if (mj.__version__, ort.__version__) != ("3.12.0", "1.23.2"):
        raise ValueError("Robustness requires native MuJoCo 3.12.0 and Python ORT 1.23.2")
    if output.exists():
        raise FileExistsError(output)
    archived = json.loads(reference_path.read_text())
    actor_sha = digest(actor)
    if (archived["status"] != "COMPLETE" or archived["seed"] != SEED or tuple(archived["starts_m"]) != STARTS or
            archived["rubric"] != RUBRIC or
            any(archived["arm_onnx_sha256"][arm] != actor_sha for arm in ("ame2_map", "blackout"))):
        raise ValueError("Stress sweeps require the same paired r4 actor and scoring protocol")
    reference = {arm: {(row["terrain"], row["x_start_m"]): row for row in archived["trajectories"][arm]}
                 for arm in ("ame2_map", "blackout")}
    session, scale = session_for(actor, "ame2_map")
    runtime = dict(backend="native_cpu", mujoco_version=mj.__version__, ort_version=ort.__version__,
                   precision="float64", robot_sha256=ROBOT_SHA, scene_sha256=SCENE_SHA,
                   physics_dt_s=PHYSICS_DT, policy_dt_s=POLICY_DT, action_scale_per_leg=scale)
    suites = {}
    for family, (terrains, groups) in PROTOCOL.items():
        suites[family] = {}
        for label, conditions in groups.items():
            suites[family][label] = []
            for condition in conditions:
                model = make_model(TerrainConfig("hard_course", seed=SEED, course_anchor=True))
                if model.qpos0.dtype != np.float64 or not math.isclose(model.opt.timestep, PHYSICS_DT):
                    raise ValueError("Expected float64 native physics at 500 Hz")
                result = run_condition(model, session, scale, condition, terrains, reference)
                suites[family][label].append(result)
                summary = result["summary"]
                print(f"{family} {condition.name}: {summary['passes']}/{summary['total']}, "
                      f"nonwheel steps={summary['nonwheel_contact_steps']}", flush=True)
    total = sum(case["summary"]["total"] for family in suites.values() for group in family.values() for case in group)
    receipt = dict(status="COMPLETE", seed=SEED, actor_sha256=actor_sha, reference_sha256=digest(reference_path),
                   runtime=runtime, starts_m=list(STARTS), rubric=RUBRIC, trials=total,
                   injection=dict(push_start_s=PUSH_START_S, push_duration_s=PUSH_DURATION_S,
                                  push_coordinates="world force at base centre of mass", noise_seed=NOISE_SEED,
                                  mask="nested body-frame boresight-first beams, rounded to nearest beam",
                                  masked_value_m=RAY_MAX, ray_count=BEAMS,
                                  delay="capture-time projection with motion compensation until delivery",
                                  friction="first (sliding) coefficient of terrain and wheel geoms",
                                  torque="scale the saturated servo torque",
                                  t3_recovery="complete the original course and safety rubric after the pulse"),
                   results=suites)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, default=ACTOR)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    evaluate(options.actor, options.reference, options.output)
