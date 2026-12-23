"""Plot independent D1 drive tests. Keep the historical #5180 replay separate."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .balance_audit import REAR, STD, PITCH
from .split_plot import FONT, INK, DIM, GRID, NEW, OLD, LABELS

MODES = (('before', '上轮策略', OLD), ('after', '本轮策略', NEW))
W, H = 1540, 1070


def plot(out):
    data = json.loads((out/'summary.json').read_text())
    with (out/'pairs.csv').open(newline='') as f:
        pairs = list(csv.DictReader(f))
    if data['scope'] != 'fresh' or len(pairs) != data['all']['trials']:
        raise ValueError('Expected the independent paired audit')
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

    text(42, 45, 'D1   /   四级 5 cm 台阶上的车速跟踪与后轮过沿', 30, INK, True)
    text(W-42, 45, f'MuJoCo 仿真    /    独立测试    /    {len(pairs)} 组配对', 18, DIM, align='right')
    text(43, 89, '每点代表一趟实测。两版采用相同指令、起距和基础策略。中速加测使用独立样本，历史回放 #5180 单独评估。', 16, DIM)
    for j, (_, name, color) in enumerate(MODES):
        x = W-337+158*j
        main.scatter(x, 88, s=92, color=color)
        text(x+17, 88, name, 18, color, True)
    rule(120)
    labels = dict(LABELS, focus='中速加测')
    ranges = {label:(lo, hi) for label, lo, hi in data['bands']}

    def panel(left, band, key, title, fmt, ticks):
        s = data[band]
        rows = [r for r in pairs if r['split'] == band]
        text(left, 156, labels[band], 20, INK, True)
        lo, hi = ranges[band]
        text(left+96, 156, f'{lo:g}–{hi:g} m/s   ·   {len(rows)} 组', 16, DIM)
        text(left, 197, title, 18, INK, True)
        ax = fig.add_axes([(left+55)/W, (H-447)/H, 273/W, 219/H])
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#9cb0bc')
        ax.tick_params(axis='both', which='both', length=0, colors=DIM, pad=7, labelsize=10.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', lw=.7, color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xticks(ticks)
        ax.set_xlim(lo-.05*(hi-lo), hi+.05*(hi-lo))
        if key == 'abs_bias_pct':
            ax.axhspan(0., 5., color='#e5f5f1', zorder=0)
            ax.axhspan(5., 10., color='#fff3dc', zorder=0)
            for y in (5., 10.):
                ax.axhline(y, color=DIM, lw=1., ls=(0, (4, 3)))
        if band == 'fast':
            ax.axhline(0., color=INK, lw=.8, zorder=1)
        for j, (mode, _, color) in enumerate(MODES):
            col = mode+'_'+key
            valid = [r for r in rows if r[col]]
            ys = [float(r[col]) for r in valid]
            metric = s[mode][key]
            if metric['valid'] != len(ys) or (ys and not np.isclose(np.mean(ys), metric['mean'])):
                raise ValueError(f'Inconsistent {band} series for {col}')
            # Concentric markers show both samples even if fast responses coincide exactly.
            ax.scatter([float(r['speed']) for r in valid], ys, s=(22 if not j else 10),
                       color=color, lw=0, alpha=.66, zorder=3+j)
            for line, value in enumerate(('mean', 'min' if band == 'fast' else 'max')):
                number = format(metric[value], fmt) if ys else '—'
                text(left+129+j*132, 524+line*38, number, 17, color, True, 'center', True)
        if key in ('abs_bias_pct', REAR):
            top = max(ax.get_ylim()[1], 10.55 if key == 'abs_bias_pct' else 1.)
            ax.set_ylim(bottom=-.025*top, top=top)
        text(left+190, 492, '指令速度   (m/s)', 15, DIM, align='center')
        for line, name in enumerate(('均值', '最小值' if band == 'fast' else '最大值')):
            text(left+7, 524+line*38, name, 16, DIM)
            text(left+195, 524+line*38, '→', 16, DIM, align='center')

    panel(42, 'low', REAR, '四级后轮过沿前向上冲量  (N·s)', '.2f', [.45, .50, .55])
    panel(409, 'low', STD, '瞬时速度标准差  (m/s)', '.4f', [.45, .50, .55])
    panel(776, 'focus', 'abs_bias_pct', '整段均速相对偏差的绝对值  (%)', '.2f', [.57, .59, .61])
    panel(1143, 'fast', 'rear23_min_edge_mm', '第二、三级后轮较小净空  (mm)', '+.2f', [.75, .775, .80])
    rule(596)

    fields = [('active_pass', '主动停稳', 418, None),
              ('active_traverse_within_10pct', '±10%', 523, None),
              ('active_traverse_within_5pct', '±5%', 603, None),
              ('abs_bias_pct', '绝对偏差 %', 746, '.2f'),
              (PITCH, '俯仰峰值 °', 878, '.2f'), (STD, '速度标准差', 1014, '.4f'),
              ('speed_span_mps', '速度峰谷差', 1152, '.3f'),
              (REAR, '后轮向上冲量', 1318, '.2f'), ('rear23_free', '两级无触沿', 1488, None)]
    text(48, 625, '工况', 16, INK, True)
    text(229, 625, '策略', 16, INK, True)
    for _, label, x, _ in fields:
        text(x, 625, label, 16, INK, True, 'right')
    for i, (band, lo, hi) in enumerate(data['bands']):
        top = 647+74*i
        s = data[band]
        if i%2 == 0:
            main.add_patch(plt.Rectangle((42, top), W-84, 74, fc='#eef7f5', ec='none', zorder=-1))
        rule(top)
        text(48, top+22, labels[band]+f"   {s['trials']} 组", 17, INK, True)
        text(48, top+52, f'{lo:g}–{hi:g} m/s', 15, DIM, num=True)
        for j, (mode, label, color) in enumerate(MODES):
            y = top+22+31*j
            text(229, y, label, 16, color, True)
            for k, _, x, fmt in fields:
                v = s[mode][k]
                if fmt:
                    v = v['mean']
                val = '—' if v is None else format(v, fmt or 'd')
                text(x, y, val, 17, color, j == 1, 'right', True)
    rule(943)
    text(43, 971, '±10% 和 ±5% 分别统计主动越阶、驶离并停稳，且 1.40 m 越阶区间均速符合对应容差的组数。中速加测图的两条虚线标出这两档容差。', 15, DIM)
    text(43, 1002, '表中连续值为逐趟平均，绝对偏差先取绝对值再平均。速度单位为 m/s，冲量单位为 N·s。未完成的测量留空，失败仍计入总组数。', 15, DIM)
    text(43, 1033, '两级无触沿要求第二、三级左右后轮在轮心过沿前均未接触对应台阶。净空为轮心过沿时轮底距踏面的高度，取两级左右后轮四次测量中的最小值。', 15, DIM)
    dest = out/'drive.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(plot(parser.parse_args().out))
