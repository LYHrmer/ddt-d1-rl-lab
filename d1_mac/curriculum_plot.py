"""Generate a paired outcome matrix from the recorded evaluations."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .split_plot import INK, DIM, NEW, OLD, GRID, FONT


def plot(root):
    data = {}
    expected = json.loads((root/'audit/audit.json').read_text())['after_sha256']
    for suite in ('terrain','stress','fresh','confirm','standard'):
        source = json.loads((root/'audit'/suite/'summary.json').read_text())
        if source['after_sha256']!=expected:
            raise ValueError('Unmatched policy')
        data[suite] = source.get('routes',source.get('groups'))
    with (root/'atec/episodes.csv').open() as f:
        tiles = [r for r in csv.DictReader(f) if r['group']=='task_a']
    if len(tiles)!=30 or json.loads((root/'atec/summary.json').read_text())['after_sha256']!=expected:
        raise ValueError('Incorrect ATEC evaluation')
    names = {f.name for f in mpl.font_manager.fontManager.ttflist}
    font = next(f for f in FONT if f in names)
    fig,ax = plt.subplots(figsize=(14,9),dpi=128)
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1400),ylim=(900,0))
    ax.axis('off')
    def text(x,y,s,size=16,color=INK,bold=False,align='left'):
        ax.text(x,y,s,fontsize=.72*size,color=color,ha=align,va='center',
                family=font,weight=650 if bold else 350)
    def box(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,color=c,lw=0))
    box(0,0,1400,92,INK)
    text(40,44,'本末科技 D1    /    地形课程与局部高程图',30,'white',True)
    text(1360,45,'MuJoCo    ·    直行    ·    0.45 – 0.80 m/s',19,'#d9e9ee',align='right')
    text(40,131,'四级楼梯综合达标次数',24,bold=True)
    text(1355,132,'从左到右为上一轮、本轮和总样本数',17,DIM,align='right')
    sets = ('terrain','stress','fresh','confirm')
    for i,(label,desc) in enumerate([('固定几何','无额外感知扰动'),('固定进深','相机与姿态扰动'),
                                     ('随机进深 A','调试后复测'),('随机进深 B','冻结后新样本')]):
        x = 415+i*269
        text(x,184,label,20,bold=True,align='center')
        text(x,210,desc,16,DIM,align='center')
    for j,(label,k) in enumerate([('6 cm','stairs_60'),('7 cm','stairs_70'),('8 cm','stairs_80'),
                                   ('碎路变坡接 6 cm','mixed_60'),('碎路变坡接 7 cm','mixed_70'),
                                   ('不等高楼梯','irregular')]):
        y = 232+j*55
        text(44,y+25,label,19,bold=True)
        for i,s in enumerate(sets):
            x = 415+i*269
            item = data[s].get('uneven' if j==5 and i==0 else k)
            if not item:
                text(x,y+24,'未设置',16,DIM,align='center')
                continue
            a,b = [item[arm]['hit'] for arm in ('before','after')]
            n = item['after']['trials']
            box(x-128,y,256,48,'#dcf4ef' if b>a else '#fff0e5' if b<a else '#f0f4f6')
            text(x,y+24,f'{a}  →  {b}   /   {n}',21,NEW if b>a else OLD if b<a else INK,True,'center')
    text(42,588,'达标要求逐级主动抬腿、通过并停稳，越阶均速误差不超过 ±10%。不等高组的起步路面和尺寸随测试集变化。',17,DIM)
    box(40,620,1320,2,GRID)
    text(40,661,'ATEC Task A    /    原尺寸 15 段独立起步',23,bold=True)
    text(1350,661,'本轮与上轮均仅平地达标',17,OLD,True,'right')
    for j,r in enumerate(tiles[1::2]):
        x = 42+88*j
        ratio = min(1.,max(0.,float(r['x_end'])/float(r['distance'])))
        text(x+39,710,str(j),16,DIM,align='center')
        box(x,735,78,12,'#e6edf1')
        box(x,735,78*ratio,12,NEW if int(r['hit']) else '#bc703d')
        text(x+39,777,f"{float(r['x_end']):.1f}",17,INK,True,'center')
    for start,n,name in [(0,2,'平地'),(2,4,'碎石'),(6,4,'正反坡'),(10,4,'正反阶梯'),(14,1,'平地')]:
        text(37+(start+n*.5)*88,817,name,17,align='center')
    text(42,865,'横条表示本轮结束时的纵向位置（米）。每段含引道和停车区，指令 0.65 m/s。未验证整条 286 m 连续路线。',17,DIM)
    fig.savefig(root/'summary.png')
    plt.close(fig)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    plot(p.parse_args().root)
