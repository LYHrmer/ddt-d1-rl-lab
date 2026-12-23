"""Reproduce the exact #6758 and #6698 failures and compare their new rollouts.

    python -m d1_mac.continuous_replay OUT --weights PATH [--case 6698] [--html-only]

Each case has its own independent simulation clock and target pair of treads.
The optional offline GIF/PNG export uses the same dependencies as hard_replay.
"""
import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np

from . import continuous_trace, hard_replay
from .confidence_replay import SAMPLE_MS, plan_records
from .robust_replay import HERE, STEP_MS, ReplayAudit, collect
from .transfer_replay import cumulative
from .transfer_trace import DT, handover

BASELINE = continuous_trace.BASELINE
ARCHIVE = HERE/'results/hard/audit'


class SecondAudit(hard_replay.WheelRates, ReplayAudit, continuous_trace.SecondAudit):
    """Front 3 / rear 2, per-wheel crossings and measured wheel velocities."""


class ThirdAudit(hard_replay.WheelRates, ReplayAudit, continuous_trace.ThirdAudit):
    """Front 4 / rear 3, per-wheel crossings and measured wheel velocities."""


# Source, scenario, physical audit, and 500 Hz load chart bounds in milliseconds.
CASES = {
    6758: ('geometry', 'terrain', ThirdAudit, 4500, 5600),
    6698: ('local', 'combined', SecondAudit, 3900, 5000),
}


def approach(case):
    factory, scenario, _ = continuous_trace.CASES[case]
    m = next(r for r in factory() if r['case'] == case and r['scenario'] == scenario)
    return dict(case=case, seed=m['seed'], speed=m['speed'], x=m['start'], scenario=scenario,
                noise_seed=m['noise_seed'], sensor_seed=m['sensor_seed'])


def analyze(case, row, steps):
    """Integrate the exact target treads over the delayed command's 180 ms window."""
    _, _, audit, lo, hi = CASES[case]
    front, rear = audit.targets
    if 'decisions' in row:
        row['decisions'] = plan_records(row['decisions'])
    trace = row.pop('trace')
    # Requested wheel offset after the one-tick delay and before clipping.
    # The final pose has no following actuation interval.
    row['wheel_delta_rad_s'] = [[p['front_wheel_delta_rad_s'], p['rear_wheel_delta_rad_s']]
                                for p in trace[::STEP_MS//SAMPLE_MS]] + [None]
    if len(row['wheel_delta_rad_s']) != len(row['wheel_rad_s']):
        raise ValueError('Inconsistent wheel clocks')
    issue = continuous_trace.rear_issue(row, steps, audit.rear_step)
    # Preserve the original solver accumulation order for exact CSV comparisons.
    for key, value in handover(row, steps, trace, audit, issue).items():
        row.setdefault(key, value)
    start, end = row['start_ms'], row['end_ms']
    if not lo <= start < end <= hi or trace[-1]['time_ms'] < hi:
        raise ValueError(f'Incomplete support trace for #{case}')
    row['impulses'] = {}
    for axle, direction, metric in [(front, '_fx_n', '_jx_ns'), (rear, '_fz_n', '_upward_impulse_ns')]:
        series = row['impulses'][axle] = cumulative(trace, axle+direction)
        np.testing.assert_allclose(series[-1][1] if series else 0., row[axle+metric], atol=1.e-8, rtol=0.)
    chart = trace[lo//SAMPLE_MS:hi//SAMPLE_MS+1]
    row['tread'] = [[p['front_tread_n'], p['rear_tread_n']] for p in chart]
    row['target_tread'] = [[p[front+'_tread_n'], p[rear+'_tread_n']] for p in chart]
    window = trace[start//SAMPLE_MS:end//SAMPLE_MS]
    for key in (front, rear):
        row[key+'_tread180_ns'] = DT*sum(t[key+'_tread_n'] for t in window)
    row['no_target_tread180_ms'] = SAMPLE_MS*sum(
        t[front+'_tread_n']+t[rear+'_tread_n']==0. for t in window)
    row['reverse180_ms'] = SAMPLE_MS*sum(t['vx_mps'] < 0. for t in window)


def verify_previous(case, report):
    """Compare the previous arm against the published episode and all four risers."""
    group, suite, audit, *_ = CASES[case]
    root = ARCHIVE/group
    summary = json.loads((root/'summary.json').read_text())
    spec = approach(case)
    if report['before_sha256'] != summary['after_sha256'] or report['cases'] != {'local':spec}:
        raise ValueError(f'Different policy or approach for #{case}')

    def saved(name):
        with (root/name).open() as source:
            return [r for r in csv.DictReader(source) if r['mode'] == 'after' and
                    r['suite'] == suite and int(r['case']) == case]

    def check(actual, ref):
        for k, v in actual.items():
            if k == 'mode' or k not in ref:
                continue
            expected = ref[k] or None
            if expected is not None and not isinstance(v, str):
                expected = float(expected)
            if expected != v:
                raise ValueError(f'#{case} archived {k}={expected} but measured {v}')

    episode, = saved('episodes.csv')
    old = report['scenes']['local']['before']
    check(spec, episode)
    # Episode aggregates blank out impacts without a subsequent crossing.
    # Check those impulses directly in the four unfiltered per-riser records.
    check({k:v for k, v in old['result'].items() if not k.endswith('_upward_impulse_ns')}, episode)
    for step, ref in zip(old['risers'], saved('risers.csv'), strict=True):
        check(step, ref)
    if (old['result']['uncrossed'] != int(episode['uncrossed_step']) or
            old['result']['uncrossed'] != audit.rear_step or
            old['risers'][audit.rear_step-1]['rear_cross_ms'] is not None):
        raise ValueError(f'Did not reproduce the rear-wheel stall in #{case}')


def annotate(html, case):
    """Show the recorded tread pair and seeds, with one scene per standalone file."""
    text = hard_replay.annotate(html)
    title = f"'#{case} · 第'+target+'承重切换'"
    description = ('上轮四轮越过第二级，后轮触及第三级后未越沿，随后退回第二级台沿之前。'
                   if case == 6758 else '上轮四轮越过第一级，后轮触及第二级后未越沿。')
    changes = {
        " $('clean').hidden=!courses.includes('clean');":
            " $('clean').hidden=$('noise').hidden=true;\n"
            " $('local').textContent=names[meta.cases.local.scenario];",
        "targetStep===3?'第三级承重切换':'二级推进与支撑'":title,
        "rect(18,60,153,82": "rect(18,60,164,82",
        "text('轮速 · rad/s',94,75,17": "text('轮速 / 补偿 · rad/s',100,75,16",
        "text(i?'后轮':'前轮',34,y,18,tint,620);":
            "text(i?'后':'前',28,y,17,tint,620);",
        "text(fixed(rates[i],2),155,y,19,tint,680,'right');":
            "text(fixed(rates[i],2),104,y,17,tint,680,'right');\n"
            "       const u=e.wheel_delta_rad_s[Math.floor(time/dt+1e-8)]?.[i];\n"
            "       const change=u==null?'—':(u>=.005?'+':'')+fixed(u,2);\n"
            "       text(change,171,y,17,tint,600,'right');",
        '每 20 ms 记录一次。':
            '每 20 ms 记录一次。右列为经过 20 ms 延迟的前后轮补偿指令，取执行器限幅前的值。',
        "。起点 '+s.x": "。几何种子 '+s.noise_seed+'，起点 '+s.x",
        "'扰动种子 '+s.noise_seed": "'感知种子 '+s.sensor_seed",
        '综合扰动下，上轮四轮越过第二级台沿，后轮触及第三级后未越沿，最终退回第二级台沿之前。':description,
        '若未触沿则用第二级后轮承重后首次后腿收腿指令加执行延迟定位。':
            '推进窗起点为该级后腿收腿指令生效时刻。',
    }
    if case == 6698:
        # Enable the target-load graph, both time labels and drop markers for
        # rear 2/front 3. Earlier players used the target graph only on rear 3.
        changes.update({
            'targetStep===3': 'targetStep===2',
            'e.front4_': 'e.front3_', 'e.rear3_': 'e.rear2_',
            '后三级':'后二级', '前四级':'前三级',
            '前轴四级':'前轴三级', '后轴三级':'后轴二级',
            '前轴第四级':'前轴第三级', '后轴第三级':'后轴第二级',
            '前轴在第四级和后轴在第三级':'前轴在第三级和后轴在第二级',
            '第三级后轮始终未触沿':'第二级后轮始终未触沿',
        })
    for source, replacement in changes.items():
        if source not in text:
            raise ValueError('Unexpected replay template at '+source[:28])
        text = text.replace(source, replacement)
    return text


def demo(out, weights, case):
    _, _, audit, lo, hi = CASES[case]
    spec = approach(case)
    encoder, report, scenes = collect(weights, BASELINE, {'local':spec}, audit, partial(analyze, case))
    for clip in scenes['local']['clips'].values():
        hard_replay.align(clip)
    verify_previous(case, report)
    report['transfer'] = dict(first='local', before='上轮策略', after='本轮策略', rear_step=audit.rear_step,
                              lo_ms=lo, hi_ms=hi, sample_ms=SAMPLE_MS)
    filename = f'D1-{case}.html'
    encoder.write(out, report, scenes, filename)
    page = out/filename
    page.write_text(annotate(page.read_text(), case))
    return report


def capture(out, report):
    case = report['cases']['local']['case']
    _, _, audit, lo, hi = CASES[case]
    local = report['scenes']['local']
    frames = hard_replay.timeline(max(local[a]['ticks'] for a in ('before','after')), lo, hi)
    index = audit.rear_step-1
    contact = local['before']['risers'][index]['rear_first_ms']
    landing = local['after']['risers'][index]['rear_loaded_ms']
    preview = STEP_MS*round((max(contact, landing or 0)+60)/STEP_MS)
    hard_replay.export(out, f'D1-{case}.html', f'D1-{case}.gif', frames, preview)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--case', type=int, choices=CASES)
    parser.add_argument('--html-only', action='store_true', help='Skip Chrome and Pillow export')
    args = parser.parse_args()
    for number in ([args.case] if args.case else CASES):
        folder = args.out/str(number)
        report = demo(folder, args.weights, number)
        if not args.html_only:
            capture(folder, report)
