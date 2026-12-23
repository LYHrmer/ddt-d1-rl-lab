"""Low-speed tracking error, duration by velocity band and front/rear ground load."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .split_plot import FONT, INK, DIM, GRID, NEW, OLD


def plot(out):
    speeds = json.loads((out/'speed.json').read_text())
    loads = json.loads((out/'load.json').read_text())
    for key in ('before_sha256','after_sha256','holdout_seed','scope'):
        if speeds[key]!=loads[key]:
            raise ValueError('Expected paired measurements from the same study')
    with (out/'speed.csv').open() as f:
        runs = [r for r in csv.DictReader(f) if r['split']=='low']
    n = loads['pairs']
    if n!=speeds['low']['pairs'] or len(runs)!=2*n:
        raise ValueError('Incomplete low-speed measurements')
    modes = [('before','上轮',OLD),('after','本轮',NEW)]
    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(12.6,7.4),facecolor='white',dpi=150)
    def text(x,y,label,size=11,color=INK,bold=False,align='left'):
        fig.text(x,y,label,va='center',ha=align,family=font,color=color,fontsize=size,
                 weight=600 if bold else 300)
    text(.048,.93,'D1   /   低速轮速跟踪与前后轴承重',20,bold=True)
    text(.048,.872,f'四级 5 cm 台阶     ·     {n} 组新起点     ·     机身经过 1.40 m 测速段     ·     2 ms 采样',11,DIM)
    text(.048,.788,'整段均速偏差    %',13,bold=True)
    ax = fig.add_axes([.072,.451,.445,.286])
    ax.axhspan(-5.,5.,color='#f2f7f7')
    ax.axhline(0.,color=INK,lw=.8)
    ax.axhline(5.,color=DIM,lw=.8,ls='--')
    ax.set(xticks=np.arange(.45,.551,.02),yticks=[-2,0,2,4,5,6],xlim=(.448,.552),ylim=(-2.45,7.2))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5,labelsize=9,colors=DIM)
    ax.grid(axis='x',lw=.4,color=GRID)
    text(.296,.384,'指令速度   m/s',10,DIM,align='center')
    text(.564,.788,'瞬时车速在各区间的时间占比',13,bold=True)
    segments = [('under_pct','低于 90%','#465d84'),('in_band_pct','90%–110%','#087e74'),
                ('over_pct','超过 110%','#b8591f')]
    for j,(_,name,c) in enumerate(segments):
        text(.602+j*.124,.718,'■  '+name,10,c,True)
    for i,(mode,name,c) in enumerate(modes):
        group = [r for r in runs if r['mode']==mode]
        ax.scatter([float(r['speed']) for r in group],[float(r['bias_pct']) for r in group],
                   color=c,s=14,alpha=.78,edgecolor='white',linewidth=.25,zorder=3)
        text(.339+.09*i,.788,'●  '+name,11,c,True)
        y = .636-.096*i
        text(.564,y,name,11,c,True)
        x = .615
        for key,_,color in segments:
            value = speeds['low'][mode][key]['mean']
            width = .335*value/100.
            fig.add_artist(plt.Rectangle((x,y-.033),width,.066,transform=fig.transFigure,
                                         facecolor=color,edgecolor='white',lw=1.))
            text(x+width/2,y,f'{value:.1f}%',11,'white',True,'center')
            x += width
    text(.564,.441,'区间边界为每趟指令的 90% 与 110%。',10,DIM)
    text(.564,.398,'先计算每趟各区间时长占比，再对同一组起点取平均。',10,DIM)
    text(.048,.307,'整段轮地支撑    含平地、触沿和踏面承重',13,bold=True)
    for i,(mode,name,c) in enumerate(modes):
        y = .23-i*.076
        text(.048,y,name,11,c,True)
        front = loads[mode]['front_pct']['mean']
        x = .103
        for v,label,color in ((front,'前轴','#45768c'),(100.-front,'后轴','#244562')):
            width = .413*v/100.
            fig.add_artist(plt.Rectangle((x,y-.03),width,.06,transform=fig.transFigure,
                                         facecolor=color,edgecolor='white',lw=1.))
            text(x+width/2,y,f'{label}   {v:.2f}%',10,'white',True,'center')
            x += width
        text(.56,y,'瞬时轴间力差占比',10,DIM)
        text(.705,y,f"{loads[mode]['instant_gap_pct']['mean']:.2f}%",12,c,True)
        text(.795,y,'累计差占比',10,DIM)
        text(.947,y,f"{loads[mode]['gap_pct']['mean']:.2f}%",12,c,True,'right')
    text(.048,.056,'瞬时差先将两轴力差取绝对值再积分，累计差先分别积分再相减取绝对值。两者均除以整段两轴总向上冲量。',10,DIM)
    fig.savefig(out/'window.png')
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    plot(parser.parse_args().out)
