"""Compare D1 pass counts and motion quality on the same successful stair approaches."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .split_plot import FONT, INK, DIM, GRID, NEW, OLD

SUITES = (
    ('previous', '上轮工况回归', '上轮回归'),
    ('grid', '历史微扰网格', '历史网格'),
    ('jitter', '邻近随机微扰', '随机微扰'),
    ('clean', '新工况 · 无扰动', '无扰动'),
    ('sensor', '仅感知扰动', '仅感知扰动'),
    ('terrain', '仅台阶变化', '仅台阶变化'),
    ('combined', '两类扰动叠加', '组合扰动'),
)
HIT = 'active_traverse_within_10pct'
STRICT = 'active_traverse_within_5pct'
REAR = 'rear_upward_impulse_ns'
FRONT = 'front_upward_impulse_ns'
ERROR = 'abs_bias_pct'
MODES = ('before', 'after')
GAIN, LOSS = '#167755', '#b63f4d'
W, H = 1650, 1138


def values(group, key):
    if key in (HIT, STRICT, 'active_pass', 'stalled'):
        return tuple(group[m][key] for m in MODES)
    out = []
    for m in MODES:
        field = group[m][key]
        if field['valid'] != group['shared_hit']:
            raise ValueError(f'Unpaired measurements for {key}')
        out.append(field['mean'])
    return tuple(out)


def change(group, key):
    a, b = values(group, key)
    return None if a is None or b is None else b-a


def fmt(v, digits, signed=False):
    if v is None:
        return '—'
    v = round(v, digits) or 0.
    sign = '+' if v > 0 and signed else ''
    return (sign+f'{v:.{digits}f}').replace('-', '−')


def plot(out):
    out = Path(out)
    data = json.loads((out/'summary.json').read_text())
    samples = [(data[key], title, short) for key, title, short in SUITES]
    if sum(g['trials'] for g, _, _ in samples) != data['trials']:
        raise ValueError('Suite counts disagree with paired audit')
    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(W/100, H/100), dpi=150, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis('off')

    def text(x, y, value, px=17, color=INK, bold=False, align='left', numeric=False):
        ax.text(x, y, value, fontsize=px*.72, ha=align, va='center', color=color,
                family='DejaVu Sans' if numeric else font,
                weight=(700 if bold else 400) if numeric else (600 if bold else 300))

    def line(x, y, x2, y2, color=GRID, width=1.):
        ax.plot([x, x2], [y, y2], color=color, lw=width, solid_capstyle='butt', zorder=1)

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x,y), w, h, fc=color, ec='none', zorder=0))

    text(44, 46, 'D1   /   四级台阶上的主动越阶、后轮支撑与车速跟踪', 32, INK, True)
    text(W-44, 46, f"MuJoCo 仿真    /    {data['trials']:,} 组配对    /    每组两版策略", 18, DIM, align='right')
    text(45, 94, '变化量为本轮减上轮。通过组数越多越好，后轮向上冲量和均速误差越小越好。各列色条单独定标。', 17, DIM)
    for x, color, label in ((1187, LOSS, '变差'), (1493, GAIN, '改善')):
        text(x, 94, label, 18, color, True)
    box(1270, 88, 74, 12, LOSS)
    box(1344, 88, 104, 12, GAIN)
    line(1344, 82, 1344, 106, INK, 1.1)
    line(42, 127, W-42, 127)
    text(44, 162, '工况', 21, INK, True)
    text(44, 205, '每组同一指令与起点', 16, DIM)
    text(228, 205, '总数', 16, DIM, align='center')
    text(681, 162, '共同', 18, INK, True, 'center')
    text(681, 205, '达标数', 16, DIM, align='center')
    columns = (
        (HIT, '主动越阶并停稳  /  ±10% 达标数', 276, 325, 399, 475, 550, 0, '变化'),
        (REAR, '四级后轮过沿前向上冲量  (N·s)', 755, 817, 904, 997, 1088, 2, '变化'),
        (ERROR, '均速跟踪误差  (%)', 1200, 1266, 1347, 1441, 1537, 2, '百分点'),
    )
    for key, title, x, before, after, delta, center, digits, delta_label in columns:
        text(x, 162, title, 20, INK, True)
        text(before, 205, '上轮', 16, OLD, True, 'right')
        text(after, 205, '本轮', 16, NEW, True, 'right')
        text(delta, 205, delta_label, 15, DIM, align='right')
        text(center, 205, '←   0   →', 15, DIM, align='center')

    maxima = {k:max([.0001] + [abs(change(g,k) or 0.) for g, _, _ in samples])
              for k in (HIT, REAR, ERROR)}
    for j, (group, title, _) in enumerate(samples):
        y = 260 + 63*j + (12 if j >= 3 else 0)
        if j in (3, 6):
            box(42, y-31, W-84, 62, '#edf6f6' if j==6 else '#f3f7fa')
        line(42, y-31, W-42, y-31)
        text(44, y, title, 18, INK, True)
        text(228, y, str(group['trials']), 18, DIM, align='center', numeric=True)
        text(681, y, str(group['shared_hit']), 19, INK, True, 'center', True)
        for key, _, _, before, after, delta, center, digits, _ in columns:
            a, b = values(group, key)
            text(before, y, fmt(a, digits), 19, OLD, False, 'right', True)
            text(after, y, fmt(b, digits), 19, NEW, True, 'right', True)
            diff = change(group, key)
            gain = (diff or 0.)*(1 if key == HIT else -1)
            color = DIM if round(gain, digits) == 0 else GAIN if gain > 0 else LOSS
            text(delta, y, fmt(diff, digits, True), 17, color, True, 'right', True)
            if diff is not None:
                half = 52 if key==HIT else 62
                width = half*gain/maxima[key]
                line(center-half, y, center+half, y, '#c9d9df', .9)
                line(center, y-13, center, y+13, '#91a9b4', 1.)
                if round(gain, digits):
                    line(center, y, center+width, y, color, 8.)
    for x in (258, 624, 735, 1177):
        line(x, 144, x, 681)
    line(42, 681, W-42, 681)
    text(44, 713, '右侧两项只比较两版均达标的工况。逐趟计算越阶均速相对指令的百分比偏差，取绝对值后再求平均。无共同达标样本时显示横线。', 16, DIM)
    text(44, 763, '补充检查', 20, INK, True)
    text(181, 763, '上轮 → 本轮', 16, DIM)
    for j, (_, _, label) in enumerate(samples):
        text(397+185*j, 763, label, 17, INK, True, 'center')
    extra = (('active_pass', '主动通过并停稳  /  组', 0),
             (STRICT, '均速容差收紧到 ±5%  /  组', 0),
             ('stalled', '卡阶  /  组', 0),
             (FRONT, '共同达标组前轮向上冲量  /  N·s', 2))
    for i, (key, label, digits) in enumerate(extra):
        y = 817+48*i
        line(42, y-24, W-42, y-24)
        text(44, y, label, 16, INK)
        for j, (group, _, _) in enumerate(samples):
            x = 397+185*j
            a, b = values(group, key)
            text(x-16, y, fmt(a, digits), 17, OLD, False, 'right', True)
            text(x, y, '→', 16, DIM, align='center')
            text(x+16, y, fmt(b, digits), 17, NEW, True, 'left', True)
    line(42, 986, W-42, 986)
    text(44, 1019, '达标要求四轮逐级主动越过、驶离、停稳，且越阶均速在指令的 ±10% 内。测量区间从首级前 25 cm 到末级后 25 cm，随实际台阶进深变化。', 16, DIM)
    text(44, 1055, '主表后四行使用同一批起点和指令，感知扰动包含深度噪声、丢帧和惯性测量误差。冲量只累计各轮轮心过沿前向上的接触分量。', 16, DIM)
    text(44, 1091, '卡阶表示仿真正常结束、车身未触地，但至少一级台沿仍有车轮未通过。卡阶数和两档达标数均以各工况的全部配对为分母。', 16, DIM)
    dest = out/'robust.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(plot(parser.parse_args().out))
