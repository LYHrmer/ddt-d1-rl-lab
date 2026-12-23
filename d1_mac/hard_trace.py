"""Compare the #6570 front-fourth / rear-third handover with and without sensor noise.

    python -m d1_mac.hard_trace OUT --weights PATH

Use the original 500 Hz physics loop, including the failed run's rollback.
All contacts are read after integration for diagnostics only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .confidence_holdout import cases
from .confidence_trace import ConfidenceAudit, stats
from .d435_run import digest
from .mixed_eval import write_csv
from .robust_audit import validate_geometry
from .robust_env import run_episode
from .split_audit import vertical_force
from .transfer_trace import DT

BASELINE = Path(__file__).parent/'results/efficient/fit/final.npz'
CASE = 6570
SUITES = ('combined', 'terrain')
VIEW = (-300, 500)


class HardAudit(ConfidenceAudit):
    """Identify support on the previous treads and horizontal tread forces."""
    def record(self, p, action):
        self.previous = [0., 0.]
        self.drive = [0., 0.]
        super().record(p, action)
        self.sample.update(front3_tread_n=self.previous[0], rear2_tread_n=self.previous[1],
                           front_tread_fx_n=self.drive[0], rear_tread_fx_n=self.drive[1])

    def tread_contact(self, ms, c, wheel, j):
        super().tread_contact(ms, c, wheel, j)
        axle = j//2
        platform = c.geom2 if c.geom1 == wheel else c.geom1
        if self.platforms[platform] == self.rear_step-1-axle:
            self.previous[axle] += max(0., vertical_force(c, self.force, wheel))
        # Contact frame force acts on geom2. Keep both signs along world x.
        sign = 1. if c.geom2 == wheel else -1.
        self.drive[axle] += sign*float(c.frame[::3] @ self.force[:3])


def measure(weights, meta, mode):
    row, steps, _ = run_episode(weights, meta['seed'], meta['speed'], meta['start'],
                                audit_type=HardAudit, scenario=meta['scenario'],
                                noise_seed=meta['noise_seed'], sensor_seed=meta['sensor_seed'])
    validate_geometry(meta, steps)
    trace = row.pop('trace')
    result = stats(row, steps, trace)
    start = result['start_ms']
    lo, hi = VIEW
    clip = [dict(case=CASE, scenario=meta['scenario'], mode=mode, **t,
                 relative_ms=t['time_ms']-start, in_dx180=int(start <= t['time_ms'] < start+180))
            for t in trace if lo <= t['time_ms']-start <= hi]
    if [r['relative_ms'] for r in clip] != list(range(lo, hi+1, 2)):
        raise ValueError('Incomplete #6570 handover')
    window = [t for t in clip if t['in_dx180']]
    onset = window[0]
    result.update(front4_start_clear_mm=onset['front4_clear_mm'],
                  front4_start_x_mm=onset['front4_x_mm'],
                  rear3_start_x_mm=onset['rear3_x_mm'],
                  rear3_peak_x180_mm=max(t['rear3_x_mm'] for t in window),
                  target_dx180_mm=180.*meta['speed'],
                  rear3_crossed=int(steps[2]['rear_edge_ms'] is not None),
                  rear3_first_ms=steps[2]['rear_first_ms'],
                  rear2_loaded_ms=steps[1]['rear_loaded_ms'],
                  crossed_steps=sum(s['crossed'] for s in steps))
    for axle in ('front', 'rear'):
        result[axle+'_tread_jx180_ns'] = DT*sum(t[axle+'_tread_fx_n'] for t in window)
    for previous in ('front3', 'rear2'):
        result[previous+'_tread180_ns'] = DT*sum(t[previous+'_tread_n'] for t in window)
    return result, clip


def diagnose(out, weights):
    arms = (('before', BASELINE), ('after', weights))
    report = dict(case=CASE, sample_ms=2, relative_view_ms=list(VIEW),
                  before_sha256=digest(BASELINE), after_sha256=digest(weights),
                  definition=dict(
                      origin='First rear retraction for step 3 plus 20 ms. If contact is absent, use the first effective retraction after rear 2 loaded.',
                      window='180 suffix and in_dx180 use [0,180) ms relative to each run’s origin. Displacements compare the 0 and 180 ms samples.',
                      tread='Vertical load is positive world z on valid tread contacts. Axle totals include old and new treads. Front 4 and rear 3 are targets.',
                      tread_jx='Signed world x impulse from all qualifying tread contacts, excluding pre-crossing edge contacts.',
                      edge='For each wheel before first crossing, signed horizontal and positive vertical force. Impulses without 180 cover the full episode.',
                      position='Mean wheel-centre x relative to the target edge. Positive means forward. Clearance uses the lower wheel bottom relative to the target tread.',
                      crossed_steps='Number crossed by all wheels at least once. steps_passed additionally requires the rearmost wheel to remain beyond the edge at the end.'))
    rows = []
    for suite in SUITES:
        meta = next(m for m in cases(suite) if m['case'] == CASE)
        report[suite] = dict(meta=meta)
        for mode, path in arms:
            r, clip = measure(path, meta, mode)
            report[suite][mode] = r
            rows.extend(clip)
            print(suite, mode, 'active', r['active_pass'], 'dx180 (mm)', r['rear3_dx180_mm'],
                  'front4 Jx180 (N s)', r['front4_jx180_ns'],
                  'no target load (ms)', r['no_target_tread180_ms'], flush=True)
    if any(digest(path) != report[mode+'_sha256'] for mode, path in arms):
        raise ValueError('Policy changed during trace capture')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'trace6570.csv', rows)
    (out/'trace6570.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    plot(out, report, rows)
    return report


def plot(out, report, rows):
    from .split_plot import DIM, FONT, GRID, INK, NEW, OLD, mpl, plt
    from matplotlib.ticker import MaxNLocator

    # Keep the old and new controllers on the same axes, aligned by the
    # effective lift command. Absolute episode times remain in the CSV.
    meta = report['combined']['meta']
    font = next(f for f in FONT if f in {name.name for name in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(15, 13.6), dpi=145, facecolor='white')

    def text(x, y, msg, size=12, color=INK, bold=False, ha='left'):
        fig.text(x, y, msg, fontsize=size, color=color, family=font,
                 weight=600 if bold else 300, va='center', ha=ha)

    text(.035, .960, 'D1   /   #6570    后轮越第三级时的承重与推进', 21, bold=True)
    text(.035, .920, f'四级不规则台阶    ·    起距 {meta["distance_m"]:.4f} m    ·    指令速度 {meta["speed"]:.5f} m/s    ·    采样间隔 2 ms', 12, DIM)
    arms = (('before', '上轮', OLD, '--'), ('after', '本轮', NEW, '-'))
    for i, (_, label, color, style) in enumerate(arms):
        x = .77 + .11*i
        fig.add_artist(mpl.lines.Line2D([x, x+.032], [.96]*2, color=color, ls=style, lw=2.6))
        text(x+.04, .96, label, 14, color, True)
    text(.965, .92, '色带为后轮收腿生效后的 180 ms', 12, DIM, ha='right')
    data = {}
    lefts = (.164, .585)
    for suite, left, title in zip(SUITES, lefts, ('不规则台阶 + 感知扰动', '仅不规则台阶')):
        text(left, .869, title, 15, bold=True)
        for i, (mode, _, color, _) in enumerate(arms):
            clip = [r for r in rows if r['scenario'] == suite and r['mode'] == mode]
            data[suite, mode] = {k:np.array([r[k] for r in clip]) for k in clip[0]}
            r = report[suite][mode]
            cross = r['rear3_edge_mm']
            status = '后轮未过沿' if cross is None else f'过沿净空 {cross:+.1f} mm'
            text(left, .835-.026*i, f'{status}     机身前移 {r["rear3_dx180_mm"]:.1f} mm     前轮台沿冲量 {r["front4_jx180_ns"]:+.1f} N·s',
                 11.5, color, True)

    charts = (('vx_mps', '机身速度', 'm/s   ·   点线为指令'),
              ('rear2_tread_n', '后轮第二级', '踏面承重  /  N'),
              ('front4_clear_mm', '前轮第四级', '轮底相对高度  /  mm'),
              ('front4_fx_n', '前轮第四级', '台沿水平力  /  N'),
              ('front4_tread_n', '前轮第四级', '踏面承重  /  N'),
              ('rear3_x_mm', '后轮第三级', '轮心距台沿  /  mm'),
              ('rear3_tread_n', '后轮第三级', '踏面承重  /  N'))
    for i, (key, label, unit) in enumerate(charts):
        y = .696 - .096*i
        text(.035, y+.054, label, 13, bold=True)
        text(.035, y+.026, unit, 10, DIM)
        values = np.concatenate([d[key] for d in data.values()])
        low, high = min(0., values.min()), max(0., values.max())
        pad = .09*max(high-low, 1.)
        for suite, left in zip(SUITES, lefts):
            ax = fig.add_axes([left, y, .378, .081])
            ax.set(xlim=VIEW, ylim=(low-pad, high+pad))
            ax.set_xticks(np.arange(VIEW[0], VIEW[1]+1, 100))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis='both', length=0, labelsize=10, pad=6, colors=DIM)
            ax.tick_params(axis='x', labelbottom=i == len(charts)-1)
            ax.spines[:].set_visible(False)
            ax.axvspan(0, 180, color='#e4f3ef', lw=0.)
            ax.grid(lw=.7, color=GRID)
            ax.axhline(0., color=DIM, lw=.9)
            if key == 'vx_mps':
                ax.axhline(meta['speed'], color=INK, lw=1.4, ls=':')
            for mode, _, color, style in arms:
                series = data[suite, mode]
                ax.plot(series['relative_ms'], series[key], color=color, ls=style, lw=1.85)
    text(.56, .069, '相对第三级后轮收腿生效的时间  (ms)', 11, DIM, ha='center')
    text(.035, .029, '各次仿真按收腿生效时刻对齐。机身前移和前轮第四级台沿水平冲量在色带内积分，负冲量表示阻碍前进。轮底相对高度取左右较低值，轮心距台沿取左右均值。', 11, DIM)
    fig.savefig(out/'trace6570.png', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    args = parser.parse_args()
    diagnose(args.out, args.weights)
