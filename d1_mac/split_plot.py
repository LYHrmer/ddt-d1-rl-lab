"""Plot D1 speed tracking and upward pre-crossing impulse from a paired audit directory."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, DIM, GRID = '#102f43', '#536d7e', '#dce6ed'
OLD, NEW = '#ae581f', '#00796f'
MODES = (('before', '上轮正式', OLD), ('after', '本轮解耦', NEW))
LABELS = {'low': '低速', 'mid': '中速', 'fast': '高速'}
W, H = 1380, 902
FONT = ['Hiragino Sans GB', 'PingFang SC', 'Noto Sans CJK SC', 'Microsoft YaHei', 'DejaVu Sans']


def plot(out):
    out = Path(out)
    data = json.loads((out/'summary.json').read_text())
    with (out/'pairs.csv').open(newline='') as f:
        pairs = list(csv.DictReader(f))
    if len(pairs) != data['all']['trials']:
        raise ValueError('Summary and pair counts disagree')
    n = len(pairs)
    fig = plt.figure(figsize=(W/100, H/100), dpi=175, facecolor='white')
    main = fig.add_axes([0, 0, 1, 1])
    main.set(xlim=(0, W), ylim=(H, 0))
    main.axis('off')
    names = {f.name for f in mpl.font_manager.fontManager.ttflist}
    font = next(f for f in FONT if f in names)

    def text(x, y, label, px=16, color=INK, bold=False, align='left', num=False):
        main.text(x, y, label, fontsize=px*.72, ha=align, va='center', color=color,
                  family='DejaVu Sans' if num else font,
                  weight=(700 if bold else 400) if num else (600 if bold else 300))

    def rule(x, y, x2, y2, color=GRID, width=1.):
        main.plot([x, x2], [y, y2], color=color, lw=width, solid_capstyle='round')

    scope = '独立测试' if data['scope'] == 'fresh' else '历史回归'
    text(45, 48, 'D1  四级 5 cm 台阶', 30, INK, True)
    rule(356, 33, 356, 64, '#adc0ca', 1.2)
    text(385, 48, '车速跟踪与台沿支撑', 30, INK, True)
    text(W-45, 48, f'MuJoCo 仿真    /    {scope}    /    {n} 组配对', 18, DIM, align='right')
    text(46, 94, '同一速度指令、起距和基础策略下，各运行两版控制器。浅绿区域为整段均速容差。', 17, DIM)
    for i, (_, label, color) in enumerate(MODES):
        x = W-326+153*i
        main.scatter(x, 94, s=92, color=color)
        text(x+17, 94, label, 18, color, True)
    rule(45, 126, W-45, 126)

    def panel(left, key, title):
        text(left, 158, title, 21, INK, True)
        ax = fig.add_axes([(left+47)/W, (H-460)/H, 558/W, 235/H])
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#a4b9c5')
        ax.tick_params(axis='both', which='both', length=0, colors=DIM, pad=7, labelsize=10.5)
        ax.set_xlim(.444, .806)
        ax.set_xticks(np.arange(.45, .801, .05))
        ax.set_axisbelow(True)
        ax.grid(axis='y', lw=.7, color=GRID)
        for x in (.55, .75):
            ax.axvline(x, color='#a5b7c0', lw=.95, ls=(0, (4, 3)), zorder=1)
        for band, lo, hi in data['bands']:
            ax.text((lo+hi)/2, 1.07, LABELS[band], color=DIM, va='center', ha='center',
                    fontsize=11.5, family=font, weight=300, transform=ax.get_xaxis_transform())
        speed = key == 'traverse_mps'
        if speed:
            v = np.array([.45, .80])
            ax.fill_between(v, .90*v, 1.10*v, color='#d8f1e8', alpha=.90, zorder=0)
            ax.plot(v, v, color=NEW, lw=1., ls=(0, (4, 3)), zorder=1)
        for mode, _, color in MODES:
            column = mode+'_'+key
            xs = [float(p['speed']) for p in pairs if p[column]]
            ys = [float(p[column]) for p in pairs if p[column]]
            ax.scatter(xs, ys, s=11, lw=0, alpha=.63, color=color, zorder=3)
        if not speed:
            ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        text(left+326, 513, '速度指令  (m/s)', 15, DIM, align='center')

    panel(45, 'traverse_mps', '整段均速  (m/s)      目标为指令的 ±10%')
    panel(709, 'upward_impulse_ns', '过沿前向上冲量  (N·s)      四轮合计，含法向力与摩擦力')
    rule(690, 149, 690, 512)
    rule(45, 538, W-45, 538)
    cols = [
        ('active_pass', '主动通过并停稳', 427, None),
        ('within', '均速达标', 548, None),
        ('overspeed', '超速', 632, None),
        ('underspeed', '欠速', 704, None),
        ('bias_mps', '均速偏差', 857, '+.3f'),
        ('traverse_rmse_mps', '跟踪误差', 1006, '.3f'),
        ('total_impulse_ns', '法向冲量', 1169, '.1f'),
        ('upward_impulse_ns', '向上冲量', 1321, '.1f'),
    ]
    text(54, 565, '指令  (m/s)', 16, DIM, True)
    text(208, 565, '策略', 16, DIM, True)
    for _, label, x, _ in cols:
        text(x, 565, label, 16, DIM, True, 'right')
    for i, (band, lo, hi) in enumerate(data['bands']):
        top = 585 + 76*i
        s = data[band]
        if i == 0:
            main.add_patch(plt.Rectangle((45, top), W-90, 76, fc='#eef7f5', ec='none', zorder=-1))
        rule(45, top, W-45, top)
        text(54, top+22, LABELS[band]+f"   {s['trials']} 组", 17, INK, True)
        text(54, top+54, f'{lo:.2f}–{hi:.2f}', 15, DIM, num=True)
        for j, (mode, label, color) in enumerate(MODES):
            y = top+22+32*j
            text(208, y, label, 16, color, True)
            for key, _, x, fmt in cols:
                value = s[mode][key]
                if fmt is None:
                    shown = f'{value}'
                elif value['mean'] is None:
                    shown = '—'
                else:
                    shown = format(value['mean'], fmt).replace('-', '−')
                text(x, y, shown, 17, color, j == 1, 'right', True)
    rule(45, 813, W-45, 813)
    text(46, 843, '计数单位为趟。均速偏差为实测减指令，跟踪误差为逐趟速度均方根误差，均以 m/s 计。速度窗口长 1.40 m。', 15, DIM)
    text(46, 872, '按各轮轮心越过台沿前的接触力计算冲量。向上冲量只累计各接触点向上的分量。表中连续量取有测量值的各趟算术平均。', 15, DIM)
    dest = out/'split.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(plot(parser.parse_args().out))
