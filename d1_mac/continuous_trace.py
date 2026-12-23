"""Replay #6758 and #6698 with matched terrain, sensing and 500 Hz diagnostics.

    python -m d1_mac.continuous_trace OUT --weights PATH

Time zero in each clip is the effective rear retraction for the original
failed step. The targets stay fixed even if a new policy clears the flight.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import hard_audit
from .d435_run import digest
from .hard_trace import VIEW
from .mixed_eval import write_csv
from .robust_audit import validate_geometry
from .robust_env import run_episode
from .split_audit import vertical_force
from .timing_eval import DELAY_MS
from .transfer_trace import AXLES, DT, TransferAudit, handover

BASELINE = Path(__file__).parent/'results/hard/fit/final.npz'


class SecondAudit(TransferAudit):
    """Follow front 3 / rear 2, retaining separate previous and target loads."""
    previous = ('front2', 'rear1')

    def record(self, p, action):
        self.tread_loads = dict.fromkeys((*self.previous, *self.targets), 0.)
        self.drive = [0., 0.]
        super().record(p, action)
        for key, force in self.tread_loads.items():
            self.sample[key+'_tread_n'] = force
        # Plant.advance clears wheel entries in action before this callback.
        # p.last still holds the previous tick's six requested corrections.
        self.sample.update(front_flex_rad=-float(action[2]), rear_flex_rad=-float(action[10]),
                           front_wheel_delta_rad_s=float(p.last[2]),
                           rear_wheel_delta_rad_s=float(p.last[5]),
                           front_tread_fx_n=self.drive[0], rear_tread_fx_n=self.drive[1],
                           pitch_deg=float(np.degrees(p.pitch())))

    def tread_contact(self, ms, c, wheel, j):
        super().tread_contact(ms, c, wheel, j)
        platform = c.geom2 if c.geom1 == wheel else c.geom1
        axle = j//2
        key = AXLES[axle] + str(self.platforms[platform]+1)
        if key in self.tread_loads:
            self.tread_loads[key] += max(0., vertical_force(c, self.force, wheel))
        sign = 1. if c.geom2 == wheel else -1.
        self.drive[axle] += sign*float(c.frame[::3] @ self.force[:3])

    def metrics(self, p, term):
        result = super().metrics(p, term)
        result[self.targets[0]+'_jx_ns'] = self.front[self.stairs[self.rear_step]]
        return result


class ThirdAudit(SecondAudit):
    rear_step = 3
    previous = ('front3', 'rear2')
    targets = ('front4', 'rear3')


CASES = {6758:(hard_audit.geometry, 'terrain', ThirdAudit),
         6698:(hard_audit.local, 'combined', SecondAudit)}


def rear_issue(row, steps, n):
    """Recorder pairs a command only when it was followed by contact."""
    step, loaded = steps[n-1], steps[n-2]['rear_loaded_ms']
    issue = step['rear_flex_ms']
    if issue is None and loaded is not None and step['rear_first_ms'] is None:
        issue = next((t for t in json.loads(row['rear_flex_times_ms']) if t+DELAY_MS >= loaded), None)
    return issue


def measure(weights, meta, mode):
    audit = CASES[meta['case']][2]
    n = audit.rear_step
    front, rear = audit.targets
    row, steps, _ = run_episode(weights, meta['seed'], meta['speed'], meta['start'],
                                audit_type=audit, scenario=meta['scenario'],
                                noise_seed=meta['noise_seed'], sensor_seed=meta['sensor_seed'])
    validate_geometry(meta, steps)
    trace = row.pop('trace')
    r = handover(row, steps, trace, audit, rear_issue(row, steps, n))
    start = r['start_ms']
    lo, hi = VIEW
    clip = [dict(case=meta['case'], scenario=meta['scenario'], mode=mode, **t,
                 relative_ms=t['time_ms']-start, in_dx180=int(start <= t['time_ms'] < r['end_ms']))
            for t in trace if lo <= t['time_ms']-start <= hi]
    if [t['relative_ms'] for t in clip] != list(range(lo, hi+1, 2)):
        raise ValueError(f"Incomplete handover for #{meta['case']}")
    w = [t for t in clip if t['in_dx180']]
    r.update(camera_frames=row['camera_frames'], dropped_frames=row['dropped_frames'],
             crossed_steps=sum(s['crossed'] for s in steps),
             uncrossed_step=next((s['step'] for s in steps if not s['crossed']), None),
             target_dx180_mm=180.*meta['speed'],
             no_target_tread180_ms=2*sum(t[front+'_tread_n']+t[rear+'_tread_n']==0. for t in w),
             reverse180_ms=2*sum(t['vx_mps']<0. for t in w),
             peak_pitch180_deg=max(abs(t['pitch_deg']) for t in w))
    r[front+'_flex_ms'] = steps[n]['front_flex_ms']
    for key in (*audit.previous, *audit.targets):
        r[key+'_tread180_ns'] = DT*sum(t[key+'_tread_n'] for t in w)
    for axle, key, step in zip(AXLES, audit.targets, (steps[n], steps[n-1])):
        r[key+'_first_ms'] = step[axle+'_first_ms']
        r[key+'_start_clear_mm'] = w[0][key+'_clear_mm']
        r[key+'_start_x_mm'] = w[0][key+'_x_mm']
        r[key+'_peak_x180_mm'] = max(t[key+'_x_mm'] for t in w)
        r[key+'_jx180_ns'] = DT*sum(t[key+'_fx_n'] for t in w)
        r[axle+'_tread_jx180_ns'] = DT*sum(t[axle+'_tread_fx_n'] for t in w)
        r[axle+'_mean_wheel_delta180_rad_s'] = sum(t[axle+'_wheel_delta_rad_s'] for t in w)/len(w)
    return r, clip


def diagnose(out, weights):
    arms = (('before', BASELINE), ('after', weights))
    hashes = {mode+'_sha256':digest(path) for mode, path in arms}
    reports = {}
    out.mkdir(parents=True, exist_ok=True)
    for case, (source, scenario, audit) in CASES.items():
        meta = next(m for m in source() if m['case']==case and m['scenario']==scenario)
        report = dict(case=case, meta=meta, source=source.__name__, targets=list(audit.targets),
                      sample_ms=2, relative_view_ms=list(VIEW), **hashes,
                      definition=dict(
                          origin='Rear retraction for the selected step plus 20 ms. Without contact use the first effective retraction after previous rear support.',
                          window='180 metrics use [0,180) ms. Displacements compare the 0 and 180 ms samples. rearN_dx180_mm is body travel and rearN_wheel_dx180_mm is wheel travel.',
                          command='Positive flex is the applied knee retraction in radians. Wheel delta is the requested axle correction in rad/s before clipping the combined wheel target. Both follow the 20 ms FIFO.',
                          position='Mean wheel x and lower wheel bottom relative to the target. Crossing clearance samples each wheel at its own first crossing.',
                          tread='Positive vertical load on valid treads. Axle totals include earlier and later treads. Tread Jx includes both signs along world x.',
                          edge='Signed horizontal and positive vertical contact force before each wheel first crosses. Impulses without 180 cover the entire episode, including outside the clip.',
                          crossed_steps='Count of steps crossed at least once by all four wheels. steps_passed additionally requires remaining beyond the edge at episode end.'))
        rows = []
        for mode, path in arms:
            r, clip = measure(path, meta, mode)
            report[mode] = r
            rows.extend(clip)
            front, rear = audit.targets
            print(case, mode, 'active', r['active_pass'], rear, 'dx180 (mm)', r[rear+'_dx180_mm'],
                  front, 'Jx180 (N s)', r[front+'_jx180_ns'], 'no target tread (ms)',
                  r['no_target_tread180_ms'], flush=True)
        if any(digest(path) != hashes[mode+'_sha256'] for mode, path in arms):
            raise ValueError('Policy changed during trace capture')
        reports[case] = report
        write_csv(out/f'trace{case}.csv', rows)
        (out/f'trace{case}.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        plot(out, report, rows)
    return reports


def plot(out, report, rows):
    from .split_plot import DIM, FONT, GRID, INK, mpl, plt
    from matplotlib.ticker import MaxNLocator

    meta, case = report['meta'], report['case']
    front, rear = report['targets']
    front_num, rear_num = ('一二三四'[int(k[-1])-1] for k in (front, rear))
    course = '不规则台阶叠加感知扰动' if meta['scenario']=='combined' else '仅不规则台阶'
    font = next(f for f in FONT if f in {name.name for name in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(15, 13.5), dpi=145, facecolor='white')

    def text(x, y, msg, size=12, color=INK, bold=False):
        fig.text(x, y, msg, fontsize=size, color=color, family=font,
                 weight=600 if bold else 300, va='center')

    text(.035, .963, f'D1   /   #{case}    后轮越第{rear_num}级时的承重与推进', 21, bold=True)
    text(.035, .927, f'{course}    ·    起距 {meta["distance_m"]:.4f} m    ·    指令 {meta["speed"]:.5f} m/s    ·    采样间隔 2 ms', 12, DIM)
    colors = ('#1768ab', '#be5c18')
    for i, (label, color) in enumerate(zip((f'前轴第{front_num}级', f'后轴第{rear_num}级'), colors)):
        x = .708 + .14*i
        fig.add_artist(mpl.lines.Line2D([x, x+.025], [.963]*2, color=color, lw=2.6))
        text(x+.034, .963, label, 13, color, True)
    text(.708, .927, '色带为后轮收腿生效后的 180 ms', 12, DIM)
    sides = (('before', '上轮', .163), ('after', '本轮', .586))
    data = {}
    for mode, label, x in sides:
        clip = [t for t in rows if t['mode']==mode]
        data[mode] = {k:np.array([t[k] for t in clip]) for k in clip[0]}
        r = report[mode]
        crossing = r[rear+'_edge_mm']
        status = '后轮未过沿' if crossing is None else f'后轮过沿净空 {crossing:+.1f} mm'
        text(x, .877, f'{label}     {status}', 15, bold=True)
        text(x, .845, f'机身前移 {r[rear+"_dx180_mm"]:.1f} mm     后轮前移 {r[rear+"_wheel_dx180_mm"]:.1f} mm     前轮台沿冲量 {r[front+"_jx180_ns"]:+.1f} N·s', 11.5)
    charts = (('机身速度', 'm/s   ·   点线为指令', ('vx_mps',)),
              ('收腿指令', '膝关节  /  rad', ('front_flex_rad', 'rear_flex_rad')),
              ('轮速补偿', 'rad/s', ('front_wheel_delta_rad_s','rear_wheel_delta_rad_s')),
              ('轮心水平位置', '相对台沿  /  mm', (front+'_x_mm', rear+'_x_mm')),
              ('轮底相对高度', '相对踏面  /  mm', (front+'_clear_mm', rear+'_clear_mm')),
              ('台沿水平力', '向前为正  /  N', (front+'_fx_n', rear+'_fx_n')),
              ('踏面承重', '目标踏面  /  N', (front+'_tread_n', rear+'_tread_n')))
    for i, (title, unit, keys) in enumerate(charts):
        y = .725 - .100*i
        text(.032, y+.058, title, 13, bold=True)
        text(.032, y+.029, unit, 10, DIM)
        values = np.concatenate([d[k] for d in data.values() for k in keys])
        lo, hi = min(0., values.min()), max(0., values.max())
        pad = .08*max(hi-lo, .1)
        for mode, _, x in sides:
            ax = fig.add_axes([x, y, .378, .084])
            ax.set(xlim=VIEW, ylim=(lo-pad, hi+pad))
            ax.set_xticks(np.arange(VIEW[0], VIEW[1]+1, 100))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis='both', length=0, labelsize=10, pad=6, colors=DIM)
            ax.tick_params(axis='x', labelbottom=i == len(charts)-1)
            ax.spines[:].set_visible(False)
            ax.axvspan(0, 180, color='#e4f3ef', lw=0.)
            ax.grid(lw=.7, color=GRID)
            ax.axhline(0., color=DIM, lw=.9)
            if i==0:
                ax.axhline(meta['speed'], color=INK, lw=1.4, ls=':')
            for key, color in zip(keys, colors if i else (INK,)):
                ax.plot(data[mode]['relative_ms'], data[mode][key], color=color,
                        lw=1.8, drawstyle='steps-post' if i in (1, 2) else 'default')
    text(.398, .079, f'相对第{rear_num}级后轮收腿生效的时间  (ms)', 11, DIM)
    text(.035, .046, '上方前移距离和前轮台沿水平冲量均在色带内计算。轮速补偿为各轴叠加到基础轮速上的请求值。台沿水平力仅计轮心首次过沿前的接触。', 11, DIM)
    text(.035, .023, '轮心位置取左右轮均值，轮底相对高度取左右较低值。踏面承重仅计目标踏面，未显示上一级踏面或台沿支撑。', 11, DIM)
    fig.savefig(out/f'trace{case}.png', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    args = parser.parse_args()
    diagnose(args.out, args.weights)
