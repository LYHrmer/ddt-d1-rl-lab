"""Wheel load transfer around the second rear lift of terrain case #6082.

The audit reads the 500 Hz solver state after each physics step. It never
supplies an input to the policy. A contact with a riser before crossing and
support on a tread after crossing are recorded separately.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .d435_run import digest
from .drive_train import DriveAudit
from .mixed_eval import write_csv
from .robust_audit import get_case, validate_geometry
from .robust_env import run_episode
from .split_audit import vertical_force
from .step_env import R
from .timing_eval import DELAY_MS
from .transfer_policy import BASELINE

CASE = 6082
DT = .002
AXLES = ('front', 'rear')
EDGES = ('front3', 'rear2')


class TransferAudit(DriveAudit):
    """Measure front axle on edge n+1 and rear axle on edge n (one-based)."""
    rear_step = 2
    targets = EDGES

    def __init__(self, p, *args):
        super().__init__(p, *args)
        self.trace = []
        self.x = float(p.d.qpos[0])

    def pre_contact(self, p, i, step, j):
        super().pre_contact(p, i, step, j)
        axle = j//2
        if step is self.stairs[self.rear_step-axle]:
            c = p.d.contact[i]
            sign = 1. if c.geom2 == p.w[j] else -1.
            force = sign*(c.frame.reshape(3,3).T @ self.force[:3])
            key = self.targets[axle]
            self.sample[key+'_fx_n'] += float(force[0])
            self.sample[key+'_fz_n'] += max(0., float(force[2]))

    def tread_contact(self, ms, c, wheel, j):
        # This callback runs only for contacts meeting the passage audit thresholds.
        self.sample[AXLES[j//2]+'_tread_n'] += max(0., vertical_force(c, self.force, wheel))

    def record(self, p, action):
        # geom_xpos and contacts refer to t, qpos refers to t + dt.
        tick, x = self.count, float(p.d.qpos[0])
        self.sample = dict(time_ms=2*tick, base_x_m=self.x, vx_mps=(x-self.x)/DT,
                           front_tread_n=0., rear_tread_n=0.)
        for key in self.targets:
            self.sample[key+'_fx_n'] = self.sample[key+'_fz_n'] = 0.
        self.x = x
        super().record(p, action)
        d = p.d
        for a, edge in enumerate(self.targets):
            pair = d.geom_xpos[p.w[2*a:2*a+2]]
            step = self.stairs[self.rear_step-a]
            self.sample[edge+'_x_mm'] = float(1000.*(np.mean(pair[:,0])-step.x))
            self.sample[edge+'_clear_mm'] = float(1000.*(np.min(pair[:,2])-R-step.top))
        self.trace.append(self.sample)

    def metrics(self, p, term):
        return dict(super().metrics(p, term), trace=self.trace)


def longest_ms(mask):
    """Length of the longest contiguous true interval sampled at 500 Hz."""
    change = np.diff(np.r_[0, mask, 0].astype(int))
    lengths = np.flatnonzero(change == -1)-np.flatnonzero(change == 1)
    return 2*int(max(lengths, default=0))


def stats(row, steps, trace):
    return handover(row, steps, trace, TransferAudit, steps[1]['rear_flex_ms'])


def handover(row, steps, trace, audit_type, issue):
    """Check 500 Hz contact integrals and displacement from the command event."""
    index = audit_type.rear_step
    front, rear = steps[index], steps[index-1]
    front_key, rear_key = audit_type.targets
    start = issue + DELAY_MS if issue is not None else None
    end = start + 180 if start is not None else None
    result = {k:row[k] for k in ('active_pass', 'park_pass', 'steps_passed', 'traverse_mps',
                                  'max_pitch_deg', 'most_edges')}
    result[rear_key+'_flex_ms'] = issue
    result[rear_key+'_air_ms'] = rear['rear_command_air_ms']
    result.update(start_ms=start, end_ms=end)
    # Integrate the full episode, including contact after the plotted time range.
    for edge, step, axle in ((front_key, front, 'front'), (rear_key, rear, 'rear')):
        for field in ('edge_ms', 'edge_mm', 'loaded_ms'):
            result[edge+'_'+field] = step[axle+'_'+field]
        fx, fz = [np.array([t[edge+'_'+k+'_n'] for t in trace]) for k in ('fx','fz')]
        at = np.flatnonzero((fx!=0.) | (fz!=0.))
        result.update({edge+'_jx_ns':float(fx.sum()*DT),
                       edge+'_upward_impulse_ns':float(fz.sum()*DT),
                       edge+'_min_fx_n':float(fx.min()), edge+'_peak_fz_n':float(fz.max()),
                       edge+'_contact_ms':step[axle+'_precontact_ms'],
                       edge+'_force_start_ms':int(at[0])*2 if len(at) else None})
        np.testing.assert_allclose(result[edge+'_upward_impulse_ns'],
                                   step[axle+'_upward_impulse_ns'], atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(result[front_key+'_jx_ns'], row[front_key+'_jx_ns'], atol=1.e-8, rtol=0.)
    if end is None or end//2 >= len(trace):
        raise ValueError(f'No complete measurement window for {rear_key}')
    a, b = trace[start//2], trace[end//2]
    window = trace[start//2:end//2]
    no_tread = [r['front_tread_n']+r['rear_tread_n']==0. for r in window]
    result[rear_key+'_dx180_mm'] = 1000.*(b['base_x_m']-a['base_x_m'])
    result[rear_key+'_wheel_dx180_mm'] = b[rear_key+'_x_mm']-a[rear_key+'_x_mm']
    result.update(front_tread180_ns=DT*sum(r['front_tread_n'] for r in window),
                  rear_tread180_ns=DT*sum(r['rear_tread_n'] for r in window),
                  no_tread180_ms=2*sum(no_tread), longest_no_tread180_ms=longest_ms(no_tread),
                  start_speed_mps=a['vx_mps'], end_speed_mps=b['vx_mps'],
                  min_speed180_mps=min(r['vx_mps'] for r in window),
                  max_clear180_mm=max(t[rear_key+'_clear_mm'] for t in window))
    # The control-boundary audit samples wheel centres independently at 50 Hz.
    positions = row['positions']
    np.testing.assert_allclose(
        [result[rear_key+'_dx180_mm'], result[rear_key+'_wheel_dx180_mm']],
        [1000.*(positions[end][i]-positions[start][i]) for i in (0,1)], atol=1.e-8, rtol=0.)
    return result


LO, HI = 5100, 6000


def measure(weights, meta, mode):
    row, steps, _ = run_episode(weights, meta['seed'], meta['speed'], meta['start'],
                                audit_type=TransferAudit, scenario=meta['scenario'],
                                noise_seed=meta['noise_seed'])
    validate_geometry(meta, steps)
    trace = row.pop('trace')
    result = stats(row, steps, trace)
    clip = [dict(case=meta['case'], mode=mode, **t,
                 in_dx180=int(result['start_ms'] <= t['time_ms'] < result['end_ms']))
            for t in trace if LO <= t['time_ms'] <= HI]
    if len(clip) != (HI-LO)//2+1:
        raise ValueError('Missing #6082 physics samples')
    return result, clip


def diagnose(out, weights):
    meta = get_case('terrain', CASE)
    arms = [('before', BASELINE), ('after', weights)]
    report = dict(case=CASE, scenario='terrain', meta=meta, sample_ms=2, view_ms=[LO,HI],
                  before_sha256=digest(BASELINE), after_sha256=digest(weights),
                  definition=dict(
                      edge='Per wheel, first crossing only. Signed horizontal and positive vertical force before crossing. Impulses cover the complete episode.',
                      tread='Positive vertical force on a tread after crossing. Same surface orientation, height and normal force thresholds as the passage audit.',
                      no_tread='No tread load on either axle within 180 ms of rear retraction becoming effective. Riser force may still be present.',
                      position='Mean wheel-centre x relative to the target leading edge. Positive points forward.',
                      clearance='Lower of the two wheel bottoms relative to the target tread. Official crossing values sample each wheel at its own first crossing.'))
    rows = []
    for mode, path in arms:
        result, clip = measure(path, meta, mode)
        report[mode] = result
        rows.extend(clip)
        print(mode, 'active', result['active_pass'], 'dx180 (mm)', result['rear2_dx180_mm'],
              'front3 Jx (N s)', result['front3_jx_ns'], 'rear2 Jz (N s)',
              result['rear2_upward_impulse_ns'], flush=True)
    if any(digest(p)!=report[m+'_sha256'] for m,p in arms):
        raise ValueError('Policy changed during trace capture')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'trace6082.csv', rows)
    (out/'trace6082.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    plot(out, report, rows)
    return report


def plot(out, report, rows, *, targets=EDGES, tread_keys=('front_tread_n','rear_tread_n'),
         tread_note='各级踏面合计', gap_key='no_tread180_ms', gap_note='双轴均无踏面承重',
         course='不规则四级台阶', names=('本轮协同策略', '上轮抗扰策略')):
    """One common time axis and identical limits for each policy pair."""
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from .split_plot import DIM, FONT, GRID, INK

    width, height = 1600, 1360
    front_key, rear_key = targets
    lo, hi = report['view_ms']
    front_step, rear_step = ('一二三四'[int(k[-1])-1] for k in targets)
    front, rear = '#1768ab', '#be5c18'
    shade = '#e1f3ee'
    font = next(f for f in FONT if f in {name.name for name in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(width/100,height/100), dpi=145, facecolor='white')
    page = fig.add_axes([0,0,1,1])
    page.set(xlim=(0,width), ylim=(height,0))
    page.axis('off')

    def text(x,y,msg,size=16,color=INK,bold=False,ha='left'):
        page.text(x,y,msg,family=font,fontsize=size*.72,weight=600 if bold else 300,
                  color=color,va='center',ha=ha)

    def line(x1,y,x2,color=GRID,lw=1.):
        page.plot([x1,x2],[y,y],lw=lw,color=color)

    meta = report['meta']
    text(40, 40, f'D1   /   #{report["case"]}     后轮越第{rear_step}级时的承重与推进', 30, INK, True)
    text(40, 84, f'{course}    ·    起距 {meta["distance_m"]:.4f} m    ·    指令 {meta["speed"]:.5f} m/s    ·    采样间隔 2 ms', 18, DIM)
    for x, label, color in [(1020,f'前轴  /  目标第{front_step}级',front),(1292,f'后轴  /  目标第{rear_step}级',rear)]:
        line(x, 42, x+34, color, 3.2)
        text(x+46, 42, label, 18, color, True)
    page.fill_between([1020,1054],76,92,color=shade)
    text(1066,84,f'色带为第{rear_step}级后腿收腿生效后的 180 ms',17,DIM)
    line(40,117,width-40)
    sides = [('after',names[0],210),('before',names[1],922)]
    charts = [
        ('机身前进速度','m/s',('vx_mps',),'虚线为指令速度'),
        ('踏面承重','向上力  /  N',tread_keys,tread_note),
        ('台沿水平力','N',(front_key+'_fx_n',rear_key+'_fx_n'),'负值为向后'),
        ('台沿向上力','N',(front_key+'_fz_n',rear_key+'_fz_n'),'仅计向上分量'),
        ('轮心水平位置','mm',(front_key+'_x_mm',rear_key+'_x_mm'),'正值为越过台沿'),
        ('轮底相对高度','mm',(front_key+'_clear_mm',rear_key+'_clear_mm'),'正值为高于踏面')]
    data = {}
    for mode, label, x in sides:
        result = report[mode]
        clip = [r for r in rows if r['mode']==mode]
        data[mode] = {k:np.array([r[k] for r in clip]) for k in clip[0]}
        text(x, 151, label, 24, INK, True)
        stop = result[rear_key+'_edge_ms']
        status, color = f'第{rear_step}级后轮未过沿', '#a74626'
        if stop is not None:
            clearance = result[rear_key+'_edge_mm']
            status = f'第{rear_step}级后轮 {stop/1000.:.3f} s 过沿    ·    净空 {clearance:+.2f} mm'
            color = '#00796f' if clearance > 0. else rear
        text(x+638, 151, status, 20, color, True, 'right')
        text(x, 191, f'机身前移 {result[rear_key+"_dx180_mm"]:.1f} mm     ·     {gap_note} {result[gap_key]} ms', 18, INK)
        text(x, 225, f'前轮水平冲量 {result[front_key+"_jx_ns"]:.2f} N·s     ·     后轮向上冲量 {result[rear_key+"_upward_impulse_ns"]:.2f} N·s', 17, DIM)
    for i, (title, unit, keys, detail) in enumerate(charts):
        top = 260+i*151
        text(37, top+30, title, 20, INK, True)
        text(37, top+62, unit, 17, DIM)
        text(37, top+95, detail, 14, DIM)
        values = np.concatenate([s[k] for s in data.values() for k in keys])
        low, high = min(0., values.min()), max(0., values.max())
        pad = .08*max(high-low,1.)
        for mode, _, x in sides:
            result, series = report[mode], data[mode]
            ax = fig.add_axes([x/width,(height-top-128)/height,638/width,128/height])
            ax.set(xlim=(lo/1000.,hi/1000.),ylim=(low-pad,high+pad))
            ax.set_xticks(np.arange(lo,hi+1,100)/1000.)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis='both',length=0,labelsize=10.5,pad=6,colors=DIM)
            ax.tick_params(axis='x',labelbottom=i==len(charts)-1)
            ax.spines[:].set_visible(False)
            ax.axvspan(result['start_ms']/1000., result['end_ms']/1000., color=shade, lw=0.)
            ax.grid(lw=.7,color=GRID)
            ax.axhline(0.,color=DIM,lw=.9)
            if i==0:
                ax.axhline(meta['speed'],color=DIM,lw=1.25,ls=(0,(4,4)))
            t = series['time_ms']/1000.
            for k, color in zip(keys,(INK,) if len(keys)==1 else (front,rear)):
                v = series[k]
                if 1<=i<=3:
                    ax.fill_between(t,v,0.,color=color,alpha=.09)
                ax.plot(t,v,color=color,lw=1.85 if i else 2.25)
                if i>=4:
                    axle = k.split('_')[0]
                    when = result[axle+'_edge_ms']
                    if when is not None and lo<=when<=hi:
                        ax.scatter(when/1000.,v[(when-lo)//2],s=49,color=color,
                                   edgecolor='white',lw=1.,zorder=4)
    for _, _, x in sides:
        text(x+319,1219,'仿真时间  (s)',16,DIM,ha='center')
    line(40,1254,width-40)
    caption = ('上方的机身前移和无踏面承重时间均在色带内计算。无踏面承重期间仍可能受到台沿支撑。台沿冲量从首次接触累计到轮心首次过沿或仿真结束。'
               if gap_key == 'no_tread180_ms' else
               f'机身前移和{gap_note}时间均在色带内计算。踏面承重仅计{tread_note}，不含台沿和前一级支撑。台沿冲量累计至轮心首次过沿或仿真结束。')
    text(40,1283,caption,16,DIM)
    text(40,1319,'每条位置曲线以对应台沿为零，水平位置取左右轮心的均值，相对高度取左右轮底较低值。圆点标记按逐轮净空判据确定的过沿时刻。',16,DIM)
    fig.savefig(out/f'trace{report["case"]}.png',dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.out, args.weights)
