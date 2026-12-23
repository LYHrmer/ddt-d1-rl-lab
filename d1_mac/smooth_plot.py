"""Plot the frozen D1 policies' low-speed motion and fast rear-wheel contacts."""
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

MODES = (('before', '上轮解耦', OLD), ('after', '本轮平滑', NEW))
W, H = 1500, 943


def plot(out):
    data = json.loads((out/'summary.json').read_text())
    with (out/'pairs.csv').open() as f:
        pairs = list(csv.DictReader(f))
    if len(pairs)!=data['all']['trials']:
        raise ValueError('Summary and pair counts disagree')
    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(W/100,H/100),dpi=160,facecolor='white')
    main = fig.add_axes([0,0,1,1])
    main.set(xlim=(0,W),ylim=(H,0))
    main.axis('off')

    def text(x,y,label,px=16,color=INK,bold=False,align='left',num=False):
        main.text(x,y,label,fontsize=px*.72,ha=align,va='center',color=color,
                  family='DejaVu Sans' if num else font,
                  weight=(700 if bold else 400) if num else (600 if bold else 300))

    def rule(x,y,x2,y2,color=GRID,width=1.):
        main.plot([x,x2],[y,y2],color=color,lw=width,solid_capstyle='round')

    scope = '独立测试' if data['scope']=='fresh' else '历史回归'
    text(42,43,'D1  四级 5 cm 台阶',30,INK,True)
    rule(357,27,357,60,'#adc0ca',1.2)
    text(387,43,'机身姿态、速度波动与后轮过沿',30,INK,True)
    text(W-42,43,f'MuJoCo 仿真    /    {scope}    /    {len(pairs)} 组配对',18,DIM,align='right')
    text(43,88,'每个点代表一趟行驶。右侧各短横线表示该组均值，轮心过沿净空越高越好。',17,DIM)
    for i,(_,label,color) in enumerate(MODES):
        x = W-335+158*i
        main.scatter(x,88,s=96,color=color)
        text(x+17,88,label,18,color,True)
    rule(42,120,W-42,120)
    for x,band,title,limits in ((42,'low','低速','0.45–0.55'),(775,'fast','高速','0.75–0.80')):
        text(x,154,title,22,INK,True)
        text(x+67,154,limits+f' m/s    ·    {data[band]["trials"]} 组',18,DIM)

    def panel(left,key,title,fmt,rear=False):
        group = 'fast' if rear else 'low'
        rows = [r for r in pairs if r['split']==group]
        text(left,197,title,18,INK,True)
        ax = fig.add_axes([(left+43)/W,(H-448)/H,277/W,218/H])
        ax.spines[['left','top','right']].set_visible(False)
        ax.spines['bottom'].set_color('#a4b9c5')
        ax.tick_params(axis='both',which='both',length=0,colors=DIM,pad=7,labelsize=10.2)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.75,color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if rear:
            ax.set_xlim(-.5,1.5)
            ax.set_xticks([0,1],['第二级','第三级'],family=font,weight=300)
            if key=='edge_mm':
                ax.axhline(0.,color=INK,lw=.75,ls=(0,(3,3)),zorder=1)
        else:
            ax.set_xlim(.446,.554)
            ax.set_xticks([.45,.475,.5,.525,.55],['0.45','','0.50','','0.55'])
            text(left+182,497,'指令速度  (m/s)',15,DIM,align='center')
        jitter = np.random.default_rng(542).uniform(-.085,.085,len(rows))
        for j,(mode,_,color) in enumerate(MODES):
            keys = ['rear2_'+key,'rear3_'+key] if rear else [key]
            means = []
            for i,k in enumerate(keys):
                col, center = mode+'_'+k, i+(j-.5)*.37
                xs,ys = [],[]
                for n,r in enumerate(rows):
                    if r[col]:
                        xs.append(center+jitter[n] if rear else float(r['speed']))
                        ys.append(float(r[col]))
                if ys:
                    mean = float(np.mean(ys))
                    means.append(format(mean,fmt).replace('-','−'))
                    if rear:
                        ax.plot([center-.145,center+.145],[mean]*2,lw=2.6,color=color,zorder=4)
                else:
                    means.append('—')
                ax.scatter(xs,ys,s=11,lw=0,alpha=.39 if rear else .59,color=color,zorder=2)
            if rear:
                for i,label in enumerate(means):
                    text(left+43+277*((i+(j-.5)*.48+.5)/2),497,label,15,color,True,'center',True)
            else:
                text(left+107+j*114,530,means[0],17,color,True,'center',True)
        if rear and key=='upward_impulse_ns':
            ax.set_ylim(bottom=0.)
        if not rear:
            text(left+10,530,'均值',15,DIM)
            text(left+164,530,'→',16,DIM,align='center')
        else:
            text(left+10,497,'均值',15,DIM)

    panel(42,'max_pitch_deg','单趟最大俯仰角  (°)','.2f')
    panel(397,'speed_std_mps','瞬时速度标准差  (m/s)','.4f')
    panel(775,'upward_impulse_ns','后轮过沿前向上冲量  (N·s)','.2f',True)
    panel(1135,'edge_mm','后轮轮心过沿净空  (mm)','+.2f',True)
    rule(750,147,750,536)
    rule(42,562,W-42,562)
    fields = [('active_pass','主动并停稳',433,None),('within','均速达标',546,None),
              ('max_pitch_deg','俯仰峰值 °',689,'.2f'),('speed_std_mps','速度标准差',815,'.4f'),
              ('speed_span_mps','速度峰谷差',951,'.3f'),
              ('traverse_rmse_mps','速度 RMSE',1082,'.4f'),
              ('upward_impulse_ns','总向上冲量',1241,'.1f'),
              ('rear23_upward_impulse_ns','二、三级后轮向上冲量',1451,'.1f')]
    text(48,591,'工况',16,INK,True)
    text(225,591,'策略',16,INK,True)
    for _,label,x,_ in fields:
        text(x,591,label,16,INK,True,'right')
    for i,(band,lo,hi) in enumerate(data['bands']):
        top = 612+76*i
        s = data[band]
        if i!=1:
            main.add_patch(plt.Rectangle((42,top),W-84,76,fc='#eef7f5',ec='none',zorder=-1))
        rule(42,top,W-42,top)
        text(48,top+22,LABELS[band]+f"   {s['trials']} 组",17,INK,True)
        text(48,top+54,f'{lo:.2f}–{hi:.2f} m/s',15,DIM,num=True)
        for j,(mode,label,color) in enumerate(MODES):
            y = top+22+32*j
            text(225,y,label,16,color,True)
            for key,_,x,fmt in fields:
                v = s[mode][key]
                label = str(v) if fmt is None else '—' if v['mean'] is None else format(v['mean'],fmt)
                text(x,y,label,17,color,j==1,'right',True)
    rule(42,840,W-42,840)
    text(43,873,'表中连续量为各趟实测值的算术平均。速度单位为 m/s，统计区间为 1.40 m，均速达标要求与指令相差不超过 10%。RMSE 是相对于指令的瞬时速度均方根误差。',15,DIM)
    text(43,903,'向上冲量以 N·s 计，只累计各轮过沿前作用在轮上的向上接触分量。每级后轮净空取两侧轮心首次过沿时轮底与踏面高度差的较小值，正值也可能有提前接触。',15,DIM)
    dest = out/'smooth.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    print(plot(p.parse_args().out))
