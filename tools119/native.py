"""Run the R117 controller on the translated platform at one paired development reset."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools91.launch91 import ROOT, read, require
from tools94.common94 import arrays, digest, write
from tools110.course import CFG, TICKS
from tools111.control import SPEED_GAIN
from tools114.closed_results import parking_stop
from tools116.native import with_preview_input
from tools116.score import first_failed_section
from tools117.native import ReleaseActor, with_parking
from tools119 import course


def episode(out, seed):
    from tools110.native import MODEL_SHA, YAML_SHA, Plant, load_policy, mj
    from tools111.native import drive
    from training.d1_rl.interface import WHEEL_INDICES

    out = Path(out)
    require({p.name for p in out.iterdir()} == {"reservation.json"}, "fresh native reservation required")
    old = ROOT / f"reports/compound117/parking_{seed}/trace.npz"
    plan = read(ROOT / "docs/experiments119/registration.json")
    require(seed in plan['moving_step']['seeds'] and
            digest(old) == plan['reference_sha256'][str(old.relative_to(ROOT))], "wrong paired reference")
    counts = dict(decisions=0, servo=0, physics=0, packets=0, ray_queries=0)
    rows = defaultdict(list)
    actor = None
    try:
        session = load_policy()
        with TemporaryDirectory(prefix="d1-step119-") as tmp:
            plant = Plant(config=CFG, scene=course.make_scene(tmp), seed=seed, arm="B", eval_delay_ticks=1,
                          eval_command_sequence=[{"start_s": 0., "vx": 0., "wz": 0.}], max_transitions=TICKS)
            try:
                course.install_heightfield(plant.model, 'development')
                geometry = course.native_geometry(plant.model)
                plant.reset(seed=seed)
                height = float(plant.nominal_base_height_m)
                with np.load(old, allow_pickle=False) as ref:
                    np.testing.assert_array_equal(plant.data.qpos, ref['qpos'][0])
                    np.testing.assert_array_equal(plant.data.qvel, ref['qvel'][0])
                    require(height == float(ref['nominal_base_height_m']), 'paired reset differs')
                wheels = np.asarray(plant.dof_ids)[WHEEL_INDICES]
                actor = ReleaseActor(session, lambda: plant.data.qvel[wheels])
                loop = with_preview_input(with_parking(course.bind_drive(drive), rows), actor)
                loop(plant, actor, rows, counts, 'development', 'both', SPEED_GAIN)
            finally:
                plant.close()
        trace = actor.trace(rows)
        trace['nominal_base_height_m'] = np.asarray(height)
        for key in ('platform_bounds_m', 'platform_height_m', 'heightfield_sha256'):
            trace[key] = np.asarray(geometry[key])
        motion, _ = course.score(trace, 'development')
        lidar = course.lidar_effects(trace, trace['velocity_trim'])
        n = motion['ticks']
        packets = len(trace['capture_tick'])
        require(0 < n <= TICKS and packets <= 72 and counts == dict(decisions=n, servo=5*n, physics=10*n,
                packets=packets, ray_queries=1040*packets), 'native budget or clocks differ')
        require(n == TICKS or trace['fallen'][-1] or trace['illegal'][-1], 'unexplained early terminal')
        np.testing.assert_array_equal(trace['applied'], np.vstack((np.zeros(16), trace['issued'][:-1])))
        np.testing.assert_array_equal(trace['preview_actor_vx'], rows['actor_vx'])
        arrays(out/'trace.npz', trace)
        return dict(status='COMPLETE', seed=seed, layout='development', arm='both', gain=SPEED_GAIN,
                    step_start_m=geometry['platform_bounds_m'][0], step_end_m=geometry['platform_bounds_m'][1],
                    geometry=geometry, parking=True, nominal_base_height_m=height, actor_sha256=MODEL_SHA,
                    actuator_config_sha256=YAML_SHA, mujoco_version=mj.__version__, reference_sha256=digest(old),
                    trace_sha256=digest(out/'trace.npz'), counts=counts, motion=motion, lidar=lidar,
                    stop=parking_stop(trace['qpos'], trace['qvel']), first_failed_section=first_failed_section(motion),
                    driving_pass=n == TICKS and lidar['passed'] and not (set(motion['failed']) - {'stopped'}),
                    gate_pass=n == TICKS and motion['passed'] and lidar['passed'])
    except BaseException as error:
        partial = actor.trace(rows) if actor is not None and rows.get('raw') else {k: np.asarray(v) for k,v in rows.items()}
        arrays(out/'partial.npz', partial)
        write(out/'partial_counts.json', dict(counts=counts, error=repr(error)))
        raise
