"""Show rear-leg progress, low-speed support and fast clearance on the fresh D1 pairs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .split_plot import FONT, INK, DIM, GRID, NEW, OLD, LABELS

MODES = (('before', '上轮策略', OLD), ('after', '本轮策略', NEW))
W, H = 1500, 1024


def plot(out):
    data = json.loads((out/'summary.json').read_text())
    with (out/'pairs.csv').open(newline='') as f:
        pairs = list(csv.DictReader(f))
    with (out/'progress.csv').open(newline='') as f:
        motion = {(r['case'], r['mode']):r for r in csv.DictReader(f)}
    if data['scope'] != 'fresh' or len(pairs) != data['all']['trials'] or len(motion) != 2*len(pairs):
        raise ValueError('Expected the fresh paired audit with all rear-leg progress records')
    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(W/100, H/100), dpi=160, facecolor='white')
    main = fig.add_axes([0, 0, 1, 1])
    main.set(xlim=(0, W), ylim=(H, 0))
    main.axis('off')

    def text(x, y, label, px=16, color=INK, bold=False, align='left', num=False):
        main.text(x, y, label, fontsize=px*.72, ha=align, va='center', color=color,
                  family='DejaVu Sans' if num else font,
                  weight=(700 if bold else 400) if num else (600 if bold else 300))

    def rule(y):
        main.plot([42, W-42], [y, y], color=GRID, lw=1.)

    text(42, 45, 'D1   /   四级 5 cm 台阶上的水平推进与后轮支撑', 30, INK, True)
    text(W-42, 45, f'MuJoCo 仿真    /    独立测试    /    {len(pairs)} 组配对', 18, DIM, align='right')
    text(43, 88, '横轴均为指令速度，每点代表一趟行驶。虚线为按指令匀速前进的参考值，浅色区域为整段均速允许范围。', 16, DIM)
    for j, (_, name, color) in enumerate(MODES):
        x = W-337+158*j
        main.scatter(x, 88, s=92, color=color)
        text(x+17, 88, name, 18, color, True)
    rule(120)

    labels = dict(LABELS, focus='中速加测')
    ranges = {key:(lo, hi) for key, lo, hi in data['bands']}

    def panel(left, band, key, title, fmt):
        lo, hi = ranges[band]
        group = [r for r in pairs if r['split'] == band]
        text(left, 156, labels[band], 20, INK, True)
        text(left+99, 156, f'{len(group)} 组', 17, DIM)
        text(left, 197, title, 18, INK, True)
        ax = fig.add_axes([(left+49)/W, (H-445)/H, 270/W, 213/H])
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#9cb0bc')
        ax.tick_params(axis='both', which='both', length=0, colors=DIM, pad=7, labelsize=10.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', lw=.7, color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis = np.array([lo, hi])
        ax.set_xlim(lo-.048*(hi-lo), hi+.048*(hi-lo))
        ax.set_xticks([lo, (lo+hi)/2, hi])
        window = key == 'rear2_dx180_mm'
        if window or key == 'traverse_mps':
            ax.plot(axis, axis*(180 if window else 1), lw=1.15, ls=(0, (3, 3)), color=DIM, zorder=2)
        if key == 'traverse_mps':
            ax.fill_between(axis, .9*axis, 1.1*axis, color='#eaf5f4', zorder=0)
        if key == 'rear23_min_edge_mm':
            ax.axhline(0., color=INK, lw=.8, zorder=1)
        for j, (mode, _, color) in enumerate(MODES):
            xs, ys = [], []
            for r in group:
                y = motion[r['case'], mode][key] if window else r[mode+'_'+key]
                if y:
                    xs.append(float(r['speed']))
                    ys.append(float(y))
            ax.scatter(xs, ys, s=16, alpha=.67, color=color, lw=0, zorder=3+j)
            summary = data[band]['progress' if window else mode]
            metric = summary[mode][key] if window else summary[key]
            if metric['valid'] != len(ys) or (ys and not np.isclose(np.mean(ys), metric['mean'])):
                raise ValueError(f'Inconsistent series for {band}, {mode}, {key}')
            value = format(metric['mean'], fmt) if ys else '—'
            text(left+107+j*114, 527, value, 17, color, True, 'center', True)
        text(left+181, 493, '指令速度   (m/s)', 15, DIM, align='center')
        text(left+10, 527, '均值', 15, DIM)
        text(left+164, 527, '→', 16, DIM, align='center')

    panel(42, 'focus', 'rear2_dx180_mm', '第二级收腿后机身前移  (mm)', '.1f')
    panel(401, 'focus', 'traverse_mps', '越阶区间平均速度  (m/s)', '.3f')
    panel(760, 'low', 'rear_upward_impulse_ns', '四级后轮向上冲量合计  (N·s)', '.2f')
    panel(1119, 'fast', 'rear23_min_edge_mm', '第二、三级后轮较小净空  (mm)', '+.2f')

    rule(560)
    fields = [('active_pass', '主动并停稳', 429, None),
              ('active_traverse_within_10pct', '同时达速', 555, None),
              ('bias_pct', '均速偏差 %', 686, '+.2f'),
              ('max_pitch_deg', '俯仰峰值 °', 824, '.2f'),
              ('speed_std_mps', '速度标准差', 964, '.4f'),
              ('rear_upward_impulse_ns', '后轮向上冲量', 1121, '.2f'),
              ('rear23_upward_impulse_ns', '二、三级后轮冲量', 1316, '.2f'),
              ('rear23_free', '两级无触沿', 1451, None)]
    text(48, 590, '工况', 16, INK, True)
    text(226, 590, '策略', 16, INK, True)
    for _, label, x, _ in fields:
        text(x, 590, label, 16, INK, True, 'right')
    for i, band in enumerate(('low', 'mid', 'fast', 'focus')):
        top = 612+74*i
        lo, hi = ranges[band]
        s = data[band]
        if i%2 == 0:
            main.add_patch(plt.Rectangle((42, top), W-84, 74, fc='#eef7f5', ec='none', zorder=-1))
        rule(top)
        text(48, top+22, labels[band]+f"   {s['trials']} 组", 17, INK, True)
        text(48, top+52, f'{lo:g}–{hi:g} m/s', 15, DIM, num=True)
        for j, (mode, label, color) in enumerate(MODES):
            y = top+22+31*j
            text(226, y, label, 16, color, True)
            for key, _, x, fmt in fields:
                v = s[mode][key]
                val = str(v) if fmt is None else '—' if v['mean'] is None else format(v['mean'], fmt)
                text(x, y, val, 17, color, j == 1, 'right', True)
    rule(908)
    text(43, 934, '中速加测独立于前三档。机身前移按后轮第二级收腿指令生效后 180 ms 计算。达速要求在 1.40 m 越阶区间内，均速与指令相差不超过 10%。', 15, DIM)
    text(43, 965, '连续值为有效测量的逐趟均值，速度单位为 m/s，向上冲量单位为 N·s。两级无触沿指第二、三级左右后轮在轮心过沿前均未接触对应台阶。', 15, DIM)
    text(43, 995, '冲量统计止于轮心首次过沿。未完成的测量留空，失败仍计入总组数。两版数据完全相同时，图中绿色点与橙色点重合。', 15, DIM)
    dest = out/'advance.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(plot(parser.parse_args().out))
