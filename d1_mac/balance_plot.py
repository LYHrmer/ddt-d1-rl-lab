"""Visualize the held-out axle impulses, speed variation and pitch of the D1 pair."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .balance_audit import FRONT, REAR, TOTAL, STD, SPAN, PITCH
from .split_plot import FONT, INK, DIM, GRID, NEW, OLD, LABELS

MODES = (('before', '上轮策略', OLD), ('after', '本轮策略', NEW))
W, H = 1540, 1090


def plot(out):
    data = json.loads((out/'summary.json').read_text())
    with (out/'pairs.csv').open(newline='') as f:
        pairs = list(csv.DictReader(f))
    if data['scope'] != 'fresh' or len(pairs) != data['all']['trials']:
        raise ValueError('Expected the complete independent paired audit')
    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(W/100, H/100), dpi=160, facecolor='white')
    main = fig.add_axes([0, 0, 1, 1])
    main.set(xlim=(0, W), ylim=(H, 0))
    main.axis('off')

    def text(x, y, label, px=16, color=INK, bold=False, align='left', num=False):
        main.text(x, y, label, fontsize=px*.72, ha=align, va='center', color=color,
                  family='DejaVu Sans' if num else font,
                  weight=(700 if bold else 400) if num else (600 if bold else 300))

    def rule(y, left=42, right=W-42):
        main.plot([left, right], [y, y], color=GRID, lw=1.)

    text(42, 45, 'D1   /   四级 5 cm 台阶上的前后轴支撑、速度波动与机身俯仰', 30, INK, True)
    text(W-42, 45, f'MuJoCo 仿真    /    独立测试    /    {len(pairs)} 组配对', 18, DIM, align='right')
    text(43, 89, '同组两趟使用相同指令、起距和基础策略。下降组数只统计两版均主动完成、停稳并达速的配对。', 17, DIM)
    for j, (_, name, color) in enumerate(MODES):
        x = W-337+158*j
        main.scatter(x, 88, s=92, color=color)
        text(x+17, 88, name, 18, color, True)
    rule(120)

    # Show all levels of aggregation with the same physical x scale.
    impulses = ((FRONT, '前轴'), (REAR, '后轴'), (TOTAL, '两轴合计'),
                ('axle_gap_ns', '两轴差的绝对值'), ('axle_peak_ns', '两轴中较大值'),
                ('riser_peak_ns', '单级单轴最大值'))
    low = data['low']
    text(42, 159, '低速   /   过沿前向上冲量', 21, INK, True)
    text(690, 159, f"0.45–0.55 m/s    ·    {low['trials']} 组", 16, DIM, align='right')
    text(42, 207, '统计量', 16, DIM)
    text(301, 207, '均值   (N·s)', 16, DIM, align='center')
    text(495, 207, '上轮', 16, OLD, True, 'right')
    text(578, 207, '本轮', 16, NEW, True, 'right')
    text(690, 207, '下降组数', 16, DIM, align='right')
    scale = max([1.] + [low[m][TOTAL]['mean'] or 0. for m, _, _ in MODES])
    for i, (key, label) in enumerate(impulses):
        top = 229 + i*48
        y = top+24
        rule(top, 42, 690)
        text(42, y, label, 17, INK, key in (TOTAL, 'axle_gap_ns'))
        values = [low[m][key]['mean'] for m, _, _ in MODES]
        locs = [185+232*v/scale if v is not None else None for v in values]
        if None not in locs:
            main.plot(locs, [y, y], color='#abc0cc', lw=2.5, solid_capstyle='round')
        for j, (_, _, color) in enumerate(MODES):
            if locs[j] is not None:
                main.scatter(locs[j], y, s=(90 if not j else 55), color=color, ec='white', lw=.8, zorder=3+j)
            number = '—' if values[j] is None else f'{values[j]:.2f}'
            text(495+83*j, y, number, 17, color, True, 'right', True)
        text(690, y, str(low['improved'][key]), 17, INK, align='right', num=True)
    rule(517, 42, 690)
    text(42, 548, '每趟先按轴汇总四级，再取差的绝对值和两轴中较大的值。', 16, DIM)
    text(42, 576, '单级单轴最大值取自每趟八个过沿事件。', 16, DIM)

    def panel(left, band, title, key, fmt, ticks):
        s = data[band]
        rows = [r for r in pairs if r['split'] == band]
        text(left, 159, title, 21, INK, True)
        text(left+352, 159, f"{len(rows)} 组", 16, DIM, align='right')
        ax = fig.add_axes([(left+59)/W, (H-430)/H, 283/W, 224/H])
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#9cb0bc')
        ax.tick_params(axis='both', which='both', length=0, colors=DIM, pad=8, labelsize=10.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', lw=.7, color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xticks(ticks)
        for j, (mode, _, color) in enumerate(MODES):
            col = mode+'_'+key
            valid = [r for r in rows if r[col]]
            ys = [float(r[col]) for r in valid]
            metric = s[mode][key]
            if metric['valid'] != len(ys) or (ys and not np.isclose(np.mean(ys), metric['mean'])):
                raise ValueError(f'Inconsistent {band} series for {col}')
            ax.scatter([float(r['speed']) for r in valid], ys, s=15, color=color, lw=0, alpha=.61)
            value = format(metric['mean'], fmt) if ys else '—'
            text(left+127+j*131, 519, value, 18, color, True, 'center', True)
        text(left+196, 481, '指令速度   (m/s)', 15, DIM, align='center')
        text(left+8, 519, '均值', 16, DIM)
        text(left+193, 519, '→', 17, DIM, align='center')
        text(left+8, 552, f"下降组数   {s['improved'][key]}", 16, DIM)

    panel(747, 'low', '低速   /   速度标准差  (m/s)', STD, '.4f', [.45, .5, .55])
    panel(1143, 'mid', '中速   /   俯仰峰值  (°)', PITCH, '.2f', [.55, .6, .65, .7, .75])
    text(755, 579, f"标准差和峰谷差同时下降   {low['improved']['speed_both']} 组", 16, DIM)
    text(1151, 579, f"中速加测俯仰峰值下降   {data['focus']['improved'][PITCH]} 组", 16, DIM)
    rule(610)
    fields = [('active_traverse_within_10pct', '达标组数', 430, None),
              ('bias_pct', '均速偏差 %', 559, '+.2f'), (PITCH, '俯仰峰值 °', 685, '.2f'),
              (STD, '速度标准差', 818, '.4f'), (SPAN, '速度峰谷差', 950, '.3f'),
              (TOTAL, '总向上冲量', 1081, '.2f'), ('axle_gap_ns', '轴间绝对差', 1218, '.2f'),
              ('rear23_free', '两级无触沿', 1353, None), ('rear23_min_edge_mm', '最小净空 mm', 1490, '+.2f')]
    text(48, 640, '工况', 16, INK, True)
    text(229, 640, '策略', 16, INK, True)
    for _, label, x, _ in fields:
        text(x, 640, label, 16, INK, True, 'right')
    for i, (band, lo, hi) in enumerate(data['bands']):
        top = 663+74*i
        s = data[band]
        if i%2 == 0:
            main.add_patch(plt.Rectangle((42, top), W-84, 74, fc='#eef7f5', ec='none', zorder=-1))
        rule(top)
        text(48, top+22, dict(LABELS, focus='中速加测')[band]+f"   {s['trials']} 组", 17, INK, True)
        text(48, top+52, f'{lo:g}–{hi:g} m/s', 15, DIM, num=True)
        for j, (mode, label, color) in enumerate(MODES):
            y = top+22+31*j
            text(229, y, label, 16, color, True)
            for k, _, x, fmt in fields:
                v = s[mode][k]
                if fmt:
                    v = v['min'] if k=='rear23_min_edge_mm' else v['mean']
                val = '—' if v is None else format(v, fmt or 'd')
                text(x, y, val, 17, color, j == 1, 'right', True)
    rule(959)
    text(43, 987, '中速加测独立于前三档。达标要求四轮逐级主动越过、驶离、停稳，且在 1.40 m 越阶区间内均速与指令相差不超过 10%。', 15, DIM)
    text(43, 1018, '速度单位为 m/s。过沿前向上冲量单位为 N·s。表中连续量除最小净空外为逐趟实测值的平均。未完成的测量留空，失败仍计入总组数。', 15, DIM)
    text(43, 1049, '后两列只看第二、三级后轮。无触沿要求轮心过沿前均未接触对应台阶。最小净空为该档所有实测过沿净空的最小值，负值含软接触压入量。', 15, DIM)
    dest = out/'balance.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(plot(parser.parse_args().out))
