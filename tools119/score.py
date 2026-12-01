"""Independently score an R119 native trace or reproduce the three original development parking scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools91.launch91 import ROOT, digest, read, require
from tools111 import course as original
from tools111.control import SPEED_GAIN
from tools111.replay import check_episode
from tools116.score import SEEDS
from tools117.score import _complete_file, score_trace as score_paired
from tools118.score import score_trace as score_parking
from tools119 import course


SOURCE = ROOT / "reports/compound117/results.json"
SOURCE_SHA256 = "c81d66268f81c0e0decb8db1fe567be228f70d189b97c242edab2b51c94b3703"


def _reader(ground, score, lidar_effects):
    # R111 replay computes its own pre-edge score before reconstructing the frozen controller.
    replay = course._bind(check_episode, score=score)
    return course._bind(score_parking, ground=ground, score=score, check_episode=replay, lidar_effects=lidar_effects)


_score_candidate = _reader(course.ground, course.score, course.lidar_effects)


def _sections(motion):
    times = motion["gate_times_s"]
    sections = []
    for i in range(3):
        start = times[i] if len(times) > i else None
        end = times[i + 1] if len(times) > i + 1 else None
        speed = 1. / (end - start) if end is not None and end > start else None
        sections.append(dict(from_x_m=3+i, to_x_m=4+i, start_s=start, end_s=end, speed_m_s=speed,
                             passed=speed is not None and 1.425 <= speed <= 1.575))
    return sections


def score_trace(path, seed):
    """Score the recorded candidate using its measured contacts, states, lidar data and installed geometry."""
    path = Path(path)
    _complete_file(path)
    require(seed in SEEDS, "R119 requires one of the three paired development starts")
    guard = path.parent / "guard.json"
    if guard.exists():
        require(read(guard)["status"] == "COMPLETE", "resource-interrupted attempt cannot be scored")
    with np.load(path, allow_pickle=False) as trace:
        keys = ("platform_bounds_m", "platform_height_m", "heightfield_sha256")
        require(set(keys) <= set(trace.files), "missing native R119 platform or heightfield measurements")
        np.testing.assert_array_equal(trace["platform_bounds_m"], course.step_bounds())
        np.testing.assert_array_equal(trace["platform_height_m"], np.asarray(course.STEP_HEIGHT_M))
        require(trace["heightfield_sha256"].shape == () and
                trace["heightfield_sha256"].item() == course.HEIGHTFIELD_SHA256, "wrong native heightfield")
        terrain = {k: trace[k].tolist() for k in keys}
    row = _score_candidate(path, seed)
    failed = list(row["motion"]["failed"])
    if not row["lidar"]["speed_active"]:
        failed.append("pre_contact_lidar_speed")
    if not row["lidar"]["lift_active"]:
        failed.append("pre_contact_lidar_lift")
    require(row["gate_pass"] == (not failed), "inconsistent scientific outcome")
    return dict(row, course_geometry=terrain, sections=_sections(row["motion"]), failed_gates=failed,
                outcome="PASS" if row["gate_pass"] else "FAIL")


def verify_reference():
    """Recompute the archived R117 parking cases at their original edge and compare every original score field."""
    require(digest(SOURCE) == SOURCE_SHA256, "changed R117 results index")
    index = read(SOURCE)
    cases = index["parking_cases"]
    require([c["seed"] for c in cases] == list(SEEDS), "changed R117 development roster")
    score_old_course = _reader(*course._terrain_functions(original.step_bounds))
    rows = []
    for case in cases:
        seed = case["seed"]
        stage = f"parking_{seed}"
        trace = SOURCE.parent / stage / "trace.npz"
        speed_trace = SOURCE.parent / f"speed_{seed}" / "trace.npz"
        report = trace.parent / "report.json"
        stage_record = index["stages"][stage]
        attempt = index["attempts"][stage_record["attempt"]]
        require(stage_record["status"] == attempt["status"] == case["stage_status"] == "COMPLETE"
                and case["parking"] is True and digest(report) == attempt["files"]["report.json"]
                and digest(trace) == attempt["files"]["trace.npz"] == case["trace_sha256"],
                "unbound R117 parking archive")
        header = read(report)
        worker = header["result"]
        require(header["status"] == worker["status"] == "COMPLETE" and header["stage"] == stage
                and worker["parking"] is True and (worker["layout"], worker["arm"], worker["gain"])
                == (course.LAYOUT, "both", SPEED_GAIN), "wrong original parking controller or route")
        # This historical comparison alone reads the paired speed arm for R117's FIFO-prefix checks.
        paired = score_paired(trace, speed_trace, seed, parking=True)
        require(paired == {k: case[k] for k in paired}, f"R117 paired scores changed for {stage}")
        for key in paired.keys() & worker.keys():
            require(paired[key] == worker[key], f"original worker differs for {stage} {key}")
        measured = score_old_course(trace, seed)
        for key in measured.keys() & paired.keys():
            require(measured[key] == paired[key], f"geometry adapter differs for {stage} {key}")
        require(measured["first_projected_issue_tick"] == paired["prefix"]["first_changed_issue_tick"]
                and measured["complete_horizon"] and measured["gate_pass"], "unqualified original parking case")
        rows.append(dict(measured, report_sha256=attempt["files"]["report.json"],
                         reference_sha256=paired["reference_sha256"]))
    return dict(passed=True, verified_cases=len(rows), gate_passes=sum(r["gate_pass"] for r in rows),
                source_sha256=SOURCE_SHA256, step_start_m=original.step_bounds(course.LAYOUT)[0], cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-reference", action="store_true", help="reproduce all three sealed R117 parking cases")
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    args = parser.parse_args()
    if args.verify_reference and args.trace is None and args.seed is None:
        result = verify_reference()
    elif not args.verify_reference and args.trace is not None and args.seed is not None:
        result = score_trace(args.trace, args.seed)
    else:
        parser.error("supply TRACE.npz SEED or --verify-reference")
    print(json.dumps(result, indent=2, allow_nan=False))
