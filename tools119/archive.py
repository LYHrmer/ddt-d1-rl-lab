"""Recompute stage attribution, geometry-dependent gates and paired timing from public R119 data."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools91.launch91 import ROOT, digest, read, require, write
from tools109.run109 import GUARD_SHA
from tools113.results import compare_tree
from tools114.results import resource_summary
from tools117.score import _speed_signals
from tools119.compare import paired_timing
from tools119.run import BASE, NATIVE, PLAN_SHA, SEEDS, STAGES, protocol, task_sources, unit_name


MOVIE = ROOT/'docs/assets/compound119.mp4'


def speed_inputs(path, motion):
    """Average the actual inputs to the policy over the same centre-of-body metre gates as its speed."""
    with np.load(path, allow_pickle=False) as record:
        z = dict(record)
    _, release_tick = _speed_signals(z)
    clock = z['time'][:-1]
    times = motion['gate_times_s']
    sections = []
    for start, end in zip(times, times[1:]):
        ticks = (clock >= start) & (clock < end)
        if ticks.any():
            sections.append(dict(ticks=int(ticks.sum()),
                                 mean_lidar_drop_m_s=float(np.mean((z['base_cmd']-z['preview_actor_vx'])[ticks])),
                                 mean_encoder_trim_m_s=float(z['velocity_trim'][ticks].mean()),
                                 mean_actor_vx_m_s=float((.5*z['actor_frame_command'][ticks,0].astype(float)).mean())))
    return dict(first_fast_release_tick=release_tick, sections=sections)


def receipt(stage):
    folder = BASE/stage
    if not folder.is_dir():
        return dict(stage=stage, status='NOT_STARTED')
    g = read(folder/'guard.json')
    header = read(folder/'reservation.json')
    unit = unit_name(stage, header['attempt'])
    require(header['stage'] == stage and header['unit'] == unit and header['registration_sha256'] == PLAN_SHA,
            'unexpected worker reservation')
    require(g['supervisor_sha256'] == GUARD_SHA and g['scope'].endswith('/app.slice/'+unit+'.service')
            and g['command'][1:] == ['-B','-m','tools119.run','worker',stage,'--attempt',str(header['attempt'])]
            and g['timeout_s'] == 600 and g['new_physics_steps_in_supervisor'] == 0,
            'unexpected worker or resource supervisor')
    if g['status'] != 'COMPLETE':
        evidence = {p.relative_to(folder).as_posix():digest(p) for p in folder.rglob('*') if p.is_file()}
        return dict(stage=stage, status='PARTIAL', files=evidence, error=g['error'])
    report = read(folder/'report.json')
    require(header.items() <= report.items() and report['status'] == 'COMPLETE'
            and not any(folder.glob('*partial*')) and header['sources_sha256'] == task_sources(stage),
            'incomplete report or changed stage sources')
    for name, sha in report['files'].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts, 'unexpected receipt pathname')
        path = MOVIE if stage == 'video' and name == MOVIE.name else folder/name
        require(digest(path) == sha, 'changed recorded artifact '+name)
    return dict(stage=stage, status='COMPLETE', report_sha256=digest(folder/'report.json'),
                start_ns=header['reserved_at_unix_ns'], end_ns=report['completed_at_unix_ns'],
                resources=resource_summary(folder,g))


def summarize():
    from tools119.paired_lidar import verify
    from tools119.score import score_trace, verify_reference

    plan = protocol()
    old_scores = verify_reference()
    require(old_scores['passed'], 'failed to reproduce the original geometry')
    stages = {stage:receipt(stage) for stage in STAGES}
    complete = [r for r in stages.values() if r['status'] == 'COMPLETE']
    require(all(r['end_ns'] >= r['start_ns'] for r in complete) and
            all(a['end_ns'] <= b['start_ns'] for a,b in zip(complete,complete[1:])), 'overlapping or reordered workers')
    attribution = None
    if stages['paired_lidar']['status'] == 'COMPLETE':
        attribution = verify(BASE/'paired_lidar')
        compare_tree(attribution, read(BASE/'paired_lidar/report.json')['result'])
    cases = []
    budget = {k:0 for k in ('decisions','servo','physics','packets','ray_queries')}
    model = read(ROOT/'reports/speed110/results.json')['preflight']
    for seed,stage in zip(SEEDS,NATIVE):
        folder = BASE/stage
        if stages[stage]['status'] != 'COMPLETE':
            partial_counts = folder/'partial_counts.json'
            if partial_counts.exists():
                spent = read(partial_counts)['counts']
                for k in budget:
                    budget[k] += spent[k]
            cases.append(dict(seed=seed, status=stages[stage]['status'], gate_pass=False))
            continue
        worker = read(folder/'report.json')['result']
        case = score_trace(folder/'trace.npz',seed)
        for k in ('seed','trace_sha256','counts','motion','lidar','stop','gate_pass','driving_pass','first_failed_section'):
            compare_tree(case[k],worker[k])
        original = read(ROOT/f'reports/compound117/parking_{seed}/report.json')['result']
        require(worker['status'] == 'COMPLETE' and worker['parking'] and worker['reference_sha256'] == original['trace_sha256']
                and worker['actor_sha256'] == model['model_sha256'] and worker['actuator_config_sha256'] == model['config_sha256']
                and worker['mujoco_version'] == original['mujoco_version'] and worker['arm'] == original['arm']
                and worker['gain'] == original['gain'], 'changed controller, plant or paired reference')
        for k in budget:
            budget[k] += case['counts'][k]
        timing = paired_timing(seed, folder/'trace.npz', original, worker)
        inputs = {'original':speed_inputs(ROOT/f'reports/compound117/parking_{seed}/trace.npz',original['motion']),
                  'shifted':speed_inputs(folder/'trace.npz',worker['motion'])}
        cases.append(dict(seed=seed,status='COMPLETE',gate_pass=case['gate_pass'],motion=case['motion'],lidar=case['lidar'],
                          stop=case['stop'], first_failed_section=case['first_failed_section'],timing=timing,
                          measured_course=case['course_geometry'],sections=case['sections'],failed_gates=case['failed_gates'],
                          actual_speed_inputs=inputs,
                          reference_motion=original['motion'], reference_stop=original['stop']))
    caps = plan['moving_step']['budget']
    require(all(v <= caps[k] for k,v in budget.items()), 'native budget exceeded')
    if stages['video']['status'] == 'COMPLETE':
        from tools119.video import verify as verify_video_receipt
        v = read(BASE/'video/report.json')
        require(stages[NATIVE[0]]['status'] == 'COMPLETE' and v['files'][MOVIE.name] == digest(MOVIE)
                and 0 < MOVIE.stat().st_size <= plan['video_max_bytes'], 'unbound display')
        verify_video_receipt(v['result'], MOVIE)
    prestart = {}
    for p in sorted((BASE/'attempts').glob('*/guard.json')):
        g = read(p)
        require(not g['child_started'], 'unreported worker start')
        prestart[p.parent.name] = g['error']
    return dict(registration_sha256=PLAN_SHA, reference_verified=old_scores['verified_cases'],
                fixed_pose=attribution, cases=cases, passed=sum(r['gate_pass'] for r in cases), total=len(SEEDS),
                native_counts=budget, training_updates=0, stages=stages, prestart_failures=prestart)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    result = summarize()
    index = BASE/'results.json'
    if args.publish and not index.exists():
        write(index,result)
    else:
        compare_tree(read(index),result)
    print(json.dumps({k:result[k] for k in ('passed','total','native_counts','training_updates')},ensure_ascii=False))
