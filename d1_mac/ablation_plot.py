"""D1 paired contribution forest plots. Usage: python -m d1_mac.ablation_plot [summary.json [output.png]]."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).parent/'results/ablation'
LABELS = (
    ('no_feedback','每步反馈修正'),
    ('no_residual','残差动作'),
    ('old_reward','任务空间评分'),
    ('no_hard','困难片段采样'),
    ('no_curriculum','分阶段课程'),
    ('no_dev','独立开发集选模'),
)
METRICS = (
    ('traverse_rmse_mps', '速度跟踪均方根误差降低量', 'm/s', 1, 3),
    ('active_pass', '主动通过并停稳的成功率提升', '百分点', 100, 1),
    ('total_impulse_ns', '四轮过沿前总冲量降低量', 'N·s', 1, 1),
)
INK, DIM, GRID = '#132e3e', '#506779', '#dbe6ea'
GOOD, BAD, SAME = '#00796f', '#be551f', '#536c7b'
FONT, NUM = 'Hiragino Sans GB', 'DejaVu Sans'
W, H = 1460, 876


def number(x, digits):
    if x is None:
        return '—'
    if abs(x) < 1e-12:
        return '0'
    if abs(x) >= 1000:
        return f'{x:+.2g}'.replace('-','−')
    digits = min(digits+2,max(digits,-int(np.floor(np.log10(abs(x))))))
    if round(x,digits)==0:
        return '≈0'
    return f'{x:+.{digits}f}'.replace('-','−')


def scale(rows, multiplier, digits):
    vals = np.array([r[k]*multiplier for r in rows for k in ('ci_low','effect','ci_high')
                     if r[k] is not None and abs(r[k])>1.e-12])
    # Use linear axes unless a large observation would crush typical intervals.
    typ = max(10.**(-digits),np.median(abs(vals))) if vals.size else 10.**(-digits)
    limit = max(abs(vals),default=typ)
    transform = limit/typ>6
    def f(x):
        return np.arcsinh(x/typ) if transform else x
    def inv(x):
        return np.sinh(x)*typ if transform else x
    values = f(vals)
    radius = f(limit)
    low = min(np.min(values,initial=0.),-.22*radius)
    high = max(np.max(values,initial=0.),.22*radius)
    if transform:
        ticks = []
        for v in (low,high):
            if abs(v) < .30*(high-low):
                continue
            n = 2 if abs(v)>.55*(high-low) else 1
            for raw in inv(np.linspace(0,v,n+1)[1:]):
                ticks.append(f(float(f'{raw:.1g}')))
        ticks = sorted([0.,*ticks])
        low,high = min(low,min(ticks)),max(high,max(ticks))
    else:
        loc = MaxNLocator(nbins=4,steps=[1,2,2.5,5,10])
        ticks = [t for t in loc.tick_values(low,high) if low-1.e-10<=t<=high+1.e-10]
    padding=.055*(high-low)
    return f,inv,low-padding,high+padding,ticks,transform


def plot(src, dest):
    data = json.loads(Path(src).read_text())
    block = data['all']
    pairs = block['pairs_per_arm']
    cases, seeds = block['cases'],len(data['train_seeds'])
    full = block['arms']['full']
    nboot = data['bootstrap']['draws']
    arms = [block['contrasts'][name] for name,_ in LABELS]
    fig = plt.figure(figsize=(W/100,H/100),dpi=175,facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    ax.axis('off')
    ax.set(xlim=(0,W),ylim=(H,0))

    def text(x,y,s,px=16,c=INK,bold=False,align='left',num=False):
        return ax.text(x,y,s,color=c,va='center',ha=align,fontsize=px*.72,
                       family=NUM if num else FONT,weight=((700 if bold else 400) if num else (600 if bold else 300)),zorder=8)
    def line(x,y,x1,y1,c=GRID,lw=.8,**kw):
        return ax.plot([x,x1],[y,y1],color=c,lw=lw,solid_capstyle='round',**kw)
    def dot(x,y,c,r=4.9):
        ax.scatter(x,y,s=(r*1.44)**2,facecolor=c,edgecolor='white',lw=.9,zorder=7)
    def numberline(x,y,s,width,c=DIM):
        # One numeric line per interval, fitted even for unusual precision.
        text(x,y,s,min(14.5,width/max(len(s)*.615,1)),c,align='right',num=True)

    text(46,47,'D1 四级 5 cm 台阶',30,INK,True)
    line(345,32,345,63,'#b4c7ce',1.25)
    text(373,47,'六项设计的配对消融',30,INK,True)
    text(W-46,50,f'{cases} 组测试工况   ×   {seeds} 个训练种子   ·   每项 {pairs} 对',17,DIM,align='right')
    text(47,97,'每次仅移除一项设计，比较完整策略与对应消融组的平均表现。',17,DIM)
    dot(845,97,GOOD,6.4)
    text(860,97,'正值   完整策略更好',16,GOOD,True)
    dot(1050,97,BAD,6.4)
    text(1065,97,'负值   去除后更好',16,BAD,True)
    line(1246,97,1286,97,SAME,2.3)
    dot(1266,97,SAME)
    text(1297,97,'95% 区间',16,DIM)
    line(46,132,W-46,132,'#9db6bf',1.0)
    text(47,171,'被移除的设计',19,INK,True)
    text(47,205,'与完整策略对应比较',15,DIM)

    start, pitch, first = 248, 85, 282
    last = first+5*pitch
    for j,(name,label) in enumerate(LABELS):
        y = first+j*pitch
        if j%2==0:
            ax.add_patch(mpl.patches.Rectangle((35,y-pitch/2),W-70,pitch,facecolor='#f5f9fa',lw=0))
        n0,n1 = [arms[j][k]['n'] for k in ('traverse_rmse_mps','total_impulse_ns')]
        text(48,y-10,label,19,INK,True)
        text(48,y+16,f'双方完成   n = {n0}' if n0==n1 else f'速度 n={n0}    冲量 n={n1}',14.8,DIM)
    compressed_names = []
    for j,(metric,label,unit,m,digits) in enumerate(METRICS):
        base = start+j*395
        x0,x1 = base+28,base+204
        end = base+372
        rows = [arm[metric] for arm in arms]
        f,inv,lo,hi,ticks,compressed = scale(rows,m,digits)
        if compressed:
            compressed_names.append(('车速误差','成功率','总冲量')[j])
        def x(v):
            return x0+(v-lo)/(hi-lo)*(x1-x0)
        line(base-3,148,base-3,last+pitch/2-5,GRID,.7)
        text(base+12,166,label,18.7,INK,True)
        text(end,166,unit,16,DIM,align='right')
        ref = full[metric]
        if metric=='active_pass':
            description=f'完整策略    {ref} / {pairs}（{100*ref/pairs:.1f}%）'
        elif ref['mean'] is not None:
            description=f'完整策略    {ref["mean"]:.{digits}f} {unit}'
        else:
            description='完整策略    无有效测量'
        text(base+12,195,description,14.8,DIM)
        text(end,222,'均值差   [95% 区间]',14,DIM,align='right')
        boundaries = []
        for v in sorted(ticks,key=lambda tick:0. if abs(tick)<1.e-12 else 1./abs(tick)):
            zero = abs(v)<1.e-12
            lab = '0' if zero else f'{inv(v):.3g}'.replace('-','−')
            half = len(lab)*4.22
            if x(v)+half>end-130 or x(v)-half<base+2:
                continue
            if any(abs(x(v)-xo)<half+wo+8 for xo,wo in boundaries):
                continue
            boundaries.append((x(v),half))
            text(x(v),222,lab,13.6,INK if zero else DIM,zero,'center',True)
            line(x(v),239,x(v),last+pitch/2-4,'#89a4b1' if zero else '#e0e9ed',
                 1.1 if zero else .6,zorder=3)
        for k,row in enumerate(rows):
            y = first+k*pitch
            if row['effect'] is None:
                text(end,y,'无可比数据',16,DIM,align='right')
                continue
            v = m*row['effect']
            c = SAME if abs(v)<1.e-12 else GOOD if v>0 else BAD
            left,right = row['ci_low'],row['ci_high']
            interval = '—'
            if left is not None and right is not None:
                a,b = left*m,right*m
                line(x(f(a)),y,x(f(b)),y,c,2.8,zorder=5)
                for pos in [a,b]:
                    line(x(f(pos)),y-4,x(f(pos)),y+4,c,1.2,zorder=5)
                interval=f'[{number(a,digits)}, {number(b,digits)}]'
            dot(x(f(v)),y,c,6.8)
            text(end,y-10,number(v,digits),20,c,True,'right',True)
            numberline(end,y+15,interval,end-x1-10)
    line(46,756,W-46,756,'#b6c7cd',.95)
    text(47,786,f'车速误差与冲量仅比较双方都完成越障的 n 对。主动通过要求四轮逐级主动离地并在顶面停稳，成功率计入全部 {pairs} 对。',16,DIM)
    text(47,819,f'固定本轮训练出的模型，按速度组和基础策略分层，对测试工况整体重采样 {nboot:,} 次。95% 区间仅反映测试工况的波动。',16,DIM)
    if compressed_names:
        text(47,850,'、'.join(compressed_names)+'的横轴采用反双曲正弦刻度，刻度和标注均为原单位。',14.2,DIM)
    fig.savefig(dest,dpi=175)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'summary.json',
         Path(sys.argv[2]) if len(sys.argv)>2 else OUT/'contributions.png')
