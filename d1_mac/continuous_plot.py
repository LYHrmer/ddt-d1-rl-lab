"""Plot the paired speed grid and exact historical outcomes from a continuous audit."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from .split_plot import DIM, FONT, GRID, INK, NEW, OLD

CASES = ((6758,'terrain',3,'仅改变台阶几何'),(6698,'combined',2,'台阶几何与感知扰动'))
MODES = ('before','after')
HIT = 'active_traverse_within_10pct'
SPEEDS = np.arange(45,81)/100
STATUS = {'达标':'#138374','主动通过但车速超差':'#e4a137','未主动通过':'#8494a3','卡阶':'#be3342'}
METRICS = ('越阶均速偏差  /  %','前轮屈腿指令峰值  /  rad','后轮抬腿提前量  /  ms','后轮过沿净空  /  mm')
W,H = 1640,1370


def status(row):
    active,hit,stalled = (int(row[k]) for k in ('active_pass',HIT,'stalled'))
    if not (0<=hit<=active<=1 and 0<=stalled<=1-active):
        raise ValueError('Contradictory pass and stall flags')
    if stalled:
        return '卡阶'
    if hit:
        return '达标'
    return '主动通过但车速超差' if active else '未主动通过'


def number(value):
    if value in ('',None):
        return math.nan
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Non-finite measurement')
    return result


def data(scores,rows):
    if len(rows)!=2*len(SPEEDS):
        raise ValueError('Incomplete sweep')
    for case,suite,step,_ in CASES:
        group = sorted((r for r in rows if int(r['center'])==case),key=lambda r:float(r['speed']))
        if [float(r['speed']) for r in group]!=list(SPEEDS) or any(r['suite']!=suite for r in group):
            raise ValueError(f'Wrong speed grid for #{case}')
        fixed = ('start','seed','noise_seed','sensor_seed','distance_m',
                 *(f'rise{i}_mm' for i in range(1,5)),*(f'tread{i}_mm' for i in range(1,4)))
        if any(len({r[k] for r in group})!=1 for k in fixed):
            raise ValueError(f'Changing conditions within sweep #{case}')
        sweep,anchor = scores[f'sweep_{case}'],scores[f'anchor_{case}']
        if sweep['trials']!=len(group) or anchor['trials']!=1:
            raise ValueError('Invalid score counts')
        panel = {}
        for mode in MODES:
            flags,values = [],[]
            arm = [{k[len(mode)+1:]:v for k,v in r.items() if k.startswith(mode+'_')} for r in group]
            for k in (HIT,'active_pass','stalled'):
                if sum(int(r[k]) for r in arm)!=sweep[mode][k]:
                    raise ValueError(f'Counts disagree for #{case} {mode} {k}')
            for speed,r in zip(SPEEDS,arm,strict=True):
                flag = status(r)
                digit = r['uncrossed_step'] if flag=='卡阶' else ''
                if flag=='卡阶' and str(digit) not in ('1','2','3','4'):
                    raise ValueError('Missing stalled riser')
                flags.append((flag,digit))
                ratio = number(r['traverse_mps'])/speed
                if int(r[HIT])!=int(int(r['active_pass']) and .9<=ratio<=1.1):
                    raise ValueError('Speed and success flags disagree')
                values.append([100*(ratio-1),number(r[f'front{step}_flex_rad']),
                               number(r[f'rear{step}_lead_ms']),number(r[f'rear{step}_edge_mm'])])
            panel[mode] = (status(anchor[mode]),flags,np.array(values).T)
        yield panel


def plot(out):
    out = Path(out)
    scores = json.loads((out/'scores.json').read_text())
    with (out/'sweep/curve.csv').open(newline='') as f:
        panels = list(data(scores,list(csv.DictReader(f))))
    names = {f.name for f in mpl.font_manager.fontManager.ttflist}
    font = next(f for f in FONT if f in names)
    fig = plt.figure(figsize=(W/100,H/100),dpi=150,facecolor='white')
    main = fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    main.axis('off')

    def text(x,y,label,size=18,color=INK,bold=False,align='left'):
        main.text(x,y,label,fontsize=.72*size,color=color,va='center',ha=align,
                  family=font,weight=600 if bold else 300)

    def rect(x,y,w,h,color):
        main.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor='none'))

    rect(0,0,W,86,INK)
    text(38,43,'D1   /   两个历史卡点的跨速度复测',32,'white',True)
    text(W-38,43,'MuJoCo 仿真     /     每个工况 36 档目标车速     /     步长 0.01 m/s',19,'#e1edf2',align='right')
    for x,label,color,style,marker in ((50,'上轮',OLD,'--','o'),(190,'本轮',NEW,'-','s')):
        main.plot([x,x+52],[123,123],linestyle=style,color=color,lw=1.8)
        main.plot(x+26,123,marker,color=color,mfc='white' if marker=='o' else color,ms=6)
        text(x+66,123,label,19,color,True)
    for x,(label,color) in zip((545,713,1040,1280),STATUS.items(),strict=True):
        rect(x,114,18,18,color)
        text(x+29,123,label+('（数字为首个未越过的台阶）' if label=='卡阶' else ''),18)
    rect(W/2-1,165,2,1064,GRID)
    axes = []
    for col,((case,suite,step,condition),panel) in enumerate(zip(CASES,panels,strict=True)):
        x = 36+810*col
        left,width = x+82,674
        level = '三' if step==3 else '二'
        rect(x,161,758,62,'#edf4f7')
        text(x+14,192,f'#{case}    {condition}',22,INK,True)
        a,b = (panel[m][0] for m in MODES)
        text(x+744,192,f'原工况    {a} → {b}',17,DIM,align='right')
        s = scores[f'sweep_{case}']
        for dx,k,label in ((0,'active_pass','主动通过'),(273,HIT,'达标'),(527,'stalled','卡阶')):
            text(x+dx+11,249,f"{label}    {s['before'][k]} → {s['after'][k]}  /  36",18,INK,True)
        for j,mode in enumerate(MODES):
            y = 286+29*j
            text(x+13,y,('上轮','本轮')[j],17,(OLD,NEW)[j],True)
            for i,(flag,digit) in enumerate(panel[mode][1]):
                rect(left+i*width/36+1,y-12,width/36-2,24,STATUS[flag])
                if digit:
                    text(left+(i+.5)*width/36,y,digit,15,'white',True,'center')
        for i in range(0,36,5):
            text(left+(i+.5)*width/36,348,f'{SPEEDS[i]:.2f}',16,DIM,align='center')
        plots = []
        for index,label in enumerate(METRICS):
            top = 414+207*index
            text(x+10,top-27,('第'+level+'级 · ' if index else '')+label,19,INK,True)
            if index==0:
                text(x+748,top-27,'阴影为 ±10% 目标区间',16,DIM,align='right')
            ax = fig.add_axes([left/W,1-(top+144)/H,width/W,144/H],
                              sharey=axes[0][index] if col else None)
            plots.append(ax)
            ax.set_xlim(.445,.805)
            ax.set_xticks(SPEEDS[::5])
            ticks = (MaxNLocator(nbins=5,steps=[1,2,5,10]) if index==0 else
                     MaxNLocator(nbins=4,min_n_ticks=3))
            ax.yaxis.set_major_locator(ticks)
            ax.tick_params(colors=DIM,labelsize=11,length=0,pad=7,labelbottom=index==3)
            ax.spines[:].set_visible(False)
            ax.grid(True,color=GRID,lw=.75)
            ax.set_axisbelow(True)
            if index==0:
                ax.axhspan(-10,10,color='#edf7f4',zorder=-1)
            if index in (0,3):
                ax.axhline(0,color='#8da4b3',lw=1.)
            for mode,color,style,marker in [('before',OLD,'--','o'),('after',NEW,'-','s')]:
                ax.plot(SPEEDS,panel[mode][2][index],style,color=color,lw=1.45,marker=marker,
                        ms=5.8 if mode=='before' else 3.6,mfc='white' if mode=='before' else color)
            ax.margins(y=.11)
        axes.append(plots)
        text(left+width/2,1241,'目标车速  /  m/s',18,DIM,align='center')
    rect(36,1272,W-72,1,GRID)
    text(38,1300,'每列固定台阶尺寸、起点和传感器种子。原工况单独复测。扫描中每格代表一个目标车速，达标要求逐级主动通过、停稳且越阶均速偏差在 ±10% 内。',17,DIM)
    text(38,1336,'曲线保留失败时的测量值，缺测处断线。提前量从屈腿指令生效算到首次触阶。净空为轮心过沿时的轮底间隙，净空与屈腿峰值均取左右轮较小值。',17,DIM)
    dest = out/'continuous.png'
    try:
        fig.savefig(dest)
    finally:
        plt.close(fig)
    return dest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    print(plot(parser.parse_args().out))
