"""Reproduce the #3353 collision, forward progress and rear crossing on a common clock."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .advance_diagnose import BASELINE, FrontAudit, measure
from .mixed_eval import write_csv
from .pace_run import run_episode
from .smooth_diagnose import neighborhood
from .split_plot import DIM, FONT, GRID, INK, NEW, OLD

MODES = [('before', '上轮平滑', OLD), ('after', '本轮推进', NEW)]
W, H = 1440, 997


class TraceAudit(FrontAudit):
    """Positions and accumulated impulse at t, velocity across [t, t+2 ms)."""
    def __init__(self, p, *args):
        super().__init__(p, *args)
        self.positions = []
        self.base_x = float(p.d.qpos[0])

    def record(self, p, action):
        # MuJoCo leaves geom_xpos and contacts at t but qpos at t+2 ms.
        x = float(p.d.qpos[0])
        step = self.stairs[1]
        left, right = (1000.*(float(p.d.geom_xpos[w, 0])-step.x) for w in p.w[2:])
        self.positions.append(dict(time_ms=self.count*2, base_x_m=self.base_x,
                                   vx_mps=(x-self.base_x)/.002,
                                   front3_jx_ns=self.front[self.stairs[2]],
                                   rear2_left_x_mm=left, rear2_right_x_mm=right,
                                   rear2_min_x_mm=min(left, right)))
        self.base_x = x
        super().record(p, action)

    def metrics(self, p, term):
        return dict(super().metrics(p, term), positions=self.positions)


def collect(weights, mode, spec=None, reference=None):
    if spec is None:
        spec = next(neighborhood())
    _, seed, speed, x = spec
    check = measure((weights, mode, 0, spec)) if reference is None else reference.copy()
    if (check['mode'], check['seed'], check['speed'], check['x']) != (mode, seed, speed, x):
        raise ValueError('The reference measurement used a different approach')
    row, steps, _ = run_episode(weights, seed, speed, x, audit_type=TraceAudit)
    records = row['positions']
    # Compare against a separate run of the full episode at this approach.
    start = steps[1]['rear_flex_ms'] + 20
    stop = start + 180
    dx = (records[stop//2]['base_x_m']-records[start//2]['base_x_m'])*1000.
    np.testing.assert_allclose([dx, records[-1]['front3_jx_ns']],
                               [check['dx2'], check['front3_jx_ns']], rtol=0., atol=1.e-9)
    if steps[1]['rear_edge_ms'] != check['rear2_edge_ms'] or start != check['rear2_flex_ms'] + 20:
        raise ValueError('Rear-leg timing disagrees with the independent diagnostic')
    check['start_ms'], check['stop_ms'] = start, stop
    print(mode, 'Jx (N s)', check['front3_jx_ns'], 'dx180 (mm)', dx,
          'rear 2 crossing (ms)', check['rear2_edge_ms'], flush=True)
    return check, records


def plot(out, weights):
    data = {mode: collect(path, mode) for mode, path in (('before', BASELINE), ('after', weights))}
    plot_records(out, data, 3353, 4000, 4600, 100, MODES)


def plot_records(out, data, case, lo, hi, tick_ms, modes):
    """Write matched raw samples and a synchronized three-panel comparison."""
    speed = data['before'][0]['speed']
    rows, series = [], {}
    for mode, (check, records) in data.items():
        clip = [r for r in records if lo <= r['time_ms'] <= hi]
        if len(clip) != (hi-lo)//2+1:
            raise ValueError(f'Missing 500 Hz measurements for #{case}')
        for r in clip:
            rows.append(dict(case=case, mode=mode, speed=speed, **r,
                             in_dx180=int(check['start_ms'] <= r['time_ms'] < check['stop_ms'])))
        series[mode] = {k: np.array([r[k] for r in clip]) for k in clip[0]}
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/f'trace{case}.csv', rows)

    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(W/100, H/100), dpi=150, facecolor='white')
    page = fig.add_axes([0, 0, 1, 1])
    page.set(xlim=(0, W), ylim=(H, 0))
    page.axis('off')

    def text(x, y, label, size=17, color=INK, bold=False, align='left', num=False):
        page.text(x, y, label, fontsize=.72*size, ha=align, va='center', color=color,
                  family='DejaVu Sans' if num else font,
                  weight=(700 if bold else 400) if num else (600 if bold else 300))

    def rule(x1, y1, x2, y2, color=GRID, width=1.):
        page.plot([x1, x2], [y1, y2], color=color, lw=width)

    text(44, 45, f'D1   /   #{case}', 29, INK, True)
    rule(273, 26, 273, 64, '#adc0ca')
    text(304, 45, '后轮越第二级时，前轮正在爬第三级', 30, INK, True)
    text(44, 91, f'指令 {speed:.5f} m/s    ·    起距 {2.-data["before"][0]["x"]:.5f} m    ·    四级 5 cm 台阶    ·    MuJoCo 仿真，间隔 2 ms', 18, DIM)
    for i, (_, label, color) in enumerate(modes):
        x = 1050 + 188*i
        rule(x, 54, x+34, 54, color, 3.)
        text(x+49, 54, label, 20, color, True)
    rule(44, 126, W-44, 126)
    rule(1006, 154, 1006, 873)

    def panel(y, key, title, side, metric, fmt, caption):
        text(44, y, title, 22, INK, True)
        text(1043, y, side, 19, INK, True)
        ax = fig.add_axes([104/W, (H-y-191)/H, 856/W, 158/H])
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#a4b9c5')
        ax.set_xlim(lo/1000., hi/1000.)
        ax.set_xticks(np.arange(lo, hi+1, tick_ms)/1000.)
        ax.tick_params(length=0, pad=6, labelsize=11, colors=DIM)
        ax.set_axisbelow(True)
        ax.grid(lw=.8, color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.axhline(0., color=DIM, lw=1.05)
        if key == 'vx_mps':
            ax.axhline(speed, color=DIM, lw=1.15, ls=(0, (4, 4)))
            text(960, y, '虚线为指令速度', 16, DIM, align='right')
        if key == 'rear2_min_x_mm':
            text(960, y, '零线为第二级台沿', 16, DIM, align='right')
        for i, (mode, label, color) in enumerate(modes):
            check = data[mode][0]
            t, val = series[mode]['time_ms']/1000., series[mode][key]
            ax.plot(t, val, lw=2.45, color=color)
            if key == 'vx_mps':
                first, last = check['start_ms']/1000., check['stop_ms']/1000.
                ax.axvspan(first, last, color=color, alpha=.065, lw=0.)
                ax.scatter([first, last], np.interp([first, last], t, val),
                           s=44, zorder=5, edgecolor='white', lw=1., color=color)
            elif key == 'rear2_min_x_mm':
                at = np.flatnonzero(val >= 0.)
                if len(at):
                    j = at[0]
                    ax.scatter(t[j], val[j], s=58, zorder=5, edgecolor='white', color=color)
            else:
                ax.scatter(t[-1], val[-1], s=42, clip_on=False, zorder=5, color=color)
            value = check[metric]
            text(1043, y+52+44*i, label, 17, color, True)
            if value is None:
                text(1393, y+52+44*i, '未越过', 23, color, True, 'right')
            else:
                text(1393, y+52+44*i, fmt(value).replace('-', '−'), 25, color, True, 'right', True)
        for i, line in enumerate(caption):
            text(1043, y+153+i*28, line, 16, DIM)

    panel(164, 'front3_jx_ns', '前轮受到的第三级累计水平冲量  (N·s)', '前轮过沿前的水平冲量',
          'front3_jx_ns', lambda x: f'{x:.2f} N·s',
          ['向前为正，负值代表台阶对前轮的阻碍。', '左右前轮合计，分别累计至轮心过沿。'])
    panel(411, 'vx_mps', '机身前进速度  (m/s)', '收腿生效后 180 ms 内机身前移',
          'dx2', lambda x: f'{x:.1f} mm',
          ['圆点标出各自测量窗口的起止时刻。', f'按指令匀速行驶应前移 {180.*speed:.1f} mm。'])
    panel(658, 'rear2_min_x_mm', '后轮轮心相对第二级台沿的水平位置  (mm)', '第二级后轮过沿时刻',
          'rear2_edge_ms', lambda x: f'{x/1000.:.3f} s',
          ['曲线取左右后轮中靠后的一侧。', '正值表示两个轮心都已越过台沿。'])
    text(532, 906, '仿真时间  (s)', 17, DIM, align='center')
    rule(44, 932, W-44, 932)
    text(44, 962, '三幅图共用同一仿真时钟。收腿指令经过 20 ms 执行延迟后生效。过沿时刻按逐轮评测中净空较小一侧的首次过沿记录。', 16, DIM)
    fig.savefig(out/f'trace{case}.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    plot(args.out, args.weights)
