"""Render a paired Chinese scorecard for the D1 transfer audit."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .robust_plot import GAIN, LOSS, HIT, STRICT, REAR, ERROR, fmt, values
from .split_plot import FONT, INK, DIM, GRID, NEW, OLD

SUITES = (
    ('clean', '无扰动'), ('sensor', '仅感知扰动'), ('depth', '仅进深变化'),
    ('terrain', '高度和进深变化'), ('combined', '叠加感知扰动'),
    ('local_terrain', '原尺寸'), ('local_combined', '原尺寸加感知扰动'),
    ('old_clean', '无扰动'), ('old_terrain', '高度和进深变化'),
    ('old_combined', '叠加感知扰动'), ('grid', '历史微扰网格'), ('jitter', '随机微扰'),
)
PITCH, EDGE = 'max_pitch_deg', 'rear23_min_edge_mm'
W, H = 1740, 1335


def outcome(pair, mode):
    def field(key):
        return pair[mode+'_'+key]
    if int(field('stalled')):
        return '卡在第'+field('uncrossed_step')+'级'
    if not int(field('active_pass')):
        return '未主动通过并停稳'
    if not field('bias_pct'):
        return '均速区间不完整'
    bias = fmt(float(field('bias_pct')), 2, True).replace('−', '-')
    return ('达标' if int(field(HIT)) else '超出容差')+f'   {bias}%'


def plot(out):
    out = Path(out)
    data = json.loads((out/'summary.json').read_text())
    with (out/'pairs.csv').open(newline='') as f:
        pairs = list(csv.DictReader(f))
    anchor = int(data['anchor'])
    originals = {r['suite']:r for r in pairs if int(r['case']) == anchor}
    if sum(data[s]['trials'] for s,_ in SUITES) != data['trials'] or len(pairs) != data['trials']:
        raise ValueError('Inconsistent paired trial counts')
    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(W/100,H/100), dpi=150, facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W), ylim=(H,0))
    ax.axis('off')

    def text(x,y,label,px=17,color=INK,bold=False,align='left',num=False):
        ax.text(x,y,label,fontsize=.72*px,ha=align,va='center',color=color,
                family='DejaVu Sans' if num else font,
                weight=(700 if bold else 400) if num else (600 if bold else 300))

    def line(x,y,x2,y2,color=GRID,lw=1.):
        ax.plot([x,x2],[y,y2],color=color,lw=lw,solid_capstyle='butt',zorder=1)

    def box(x,y,w,h,color):
        ax.add_patch(Rectangle((x,y),w,h,fc=color,ec='none',zorder=0))

    def paired(x,y,group,key,digits=0,px=17):
        left,right = values(group,key)
        text(x-14,y,fmt(left,digits),px,OLD,False,'right',True)
        text(x,y,'→',px-1,DIM,align='center')
        text(x+14,y,fmt(right,digits),px,NEW,True,'left',True)

    text(40,48,'D1  /  四级台阶上的策略迁移测试',32,INK,True)
    text(W-40,48,f"MuJoCo 仿真    /    {data['trials']:,} 组配对    /    每组两版策略",18,DIM,align='right')
    text(40,99,'上轮',18,OLD,True)
    text(94,99,'→',17,DIM)
    text(130,99,'本轮',18,NEW,True)
    text(205,99,'同一组内固定指令、起点、台阶尺寸与传感器随机序列。色条表示达标数变化。',17,DIM)
    for x,label,color in ((1010,'减少',LOSS),(1246,'增加',GAIN)):
        text(x,99,label,17,color,True)
    box(1078,94,61,10,LOSS)
    box(1139,94,78,10,GAIN)
    line(1139,87,1139,111,INK)
    box(34,135,W-68,78,'#edf3f7')
    for x,label,note in ((208,'工况','配对测试'),(354,'总数','组'),(449,'主动过阶','并停稳 / 组'),
                         (590,'达标数','均速 ±10%'), (749,'净变化','组'), (891,'严格达标','均速 ±5%'),
                         (1014,'卡阶','组'), (1120,'共同达标','组'), (1263,'后轮向上冲量','N·s'),
                         (1443,'均速绝对误差','相对指令 / %'), (1616,'峰值俯仰角','度')):
        text(x,157,label,18,INK,True,'center')
        text(x,191,note,15,DIM,align='center')

    scale = max([1]+[abs(data[s]['after'][HIT]-data[s]['before'][HIT]) for s,_ in SUITES])
    y = 239
    sections = {0:('新起点',5), 5:(f'#{anchor}',2), 7:('历史回归',5)}
    for i,(suite,title) in enumerate(SUITES):
        g = data[suite]
        if i in sections:
            if i:
                y += 12
            label,n = sections[i]
            box(34,y-26,103,n*52,'#e9f4f3' if i==5 else '#f1f5f8')
            text(85,y+(n-1)*26,label,17,INK,True,'center')
            line(34,y-26,W-34,y-26)
        else:
            line(137,y-26,W-34,y-26)
        if i in (4,6,9):
            box(137,y-25, W-171,50,'#eff8f7')
        text(149,y,title,17,INK,True)
        text(354,y,str(g['trials']),17,DIM,align='center',num=True)
        text(1120,y,str(g['shared_hit']),18,INK,True,'center',True)
        for x,k,d in ((449,'active_pass',0),(590,HIT,0),(891,STRICT,0),(1014,'stalled',0),
                      (1263,REAR,2),(1443,ERROR,2),(1616,PITCH,2)):
            paired(x,y,g,k,d,19 if k==HIT else 17)
        diff = g['after'][HIT]-g['before'][HIT]
        color = GAIN if diff>0 else LOSS if diff<0 else DIM
        text(705,y,fmt(diff,0,True),16,color,True,'right',True)
        line(713,y,819,y,'#c7d5dd')
        line(766,y-12,766,y+12,'#819aaa')
        if diff:
            line(766,y,766+53*diff/scale,y,color,7.)
        y += 52
    line(34,y-26,W-34,y-26)
    for x in (389,520,828,1068,1169,1360,1532):
        line(x,140,x,y-26)
    text(40,894,'达标要求四轮逐级主动越过、驶离并停稳，且越阶均速偏差在容差内。右侧三列取两版均达标（±10%）的配对均值，横线代表没有共同达标样本。',16,DIM)
    line(34,926,W-34,926)
    text(40,961,f'原工况  #{anchor}',21,INK,True)
    text(40,996,'两版策略的通过结果与越阶均速偏差',16,DIM)
    for i,(s,label) in enumerate((('old_clean','标准台阶'),('old_terrain','原台阶尺寸'),
                                   ('old_combined','叠加感知扰动'))):
        p = originals[s]
        y = 1038+48*i
        text(40,y,label,17,INK,True)
        text(370,y,outcome(p,'before'),17,OLD,align='right')
        text(392,y,'→',16,DIM,align='center')
        text(414,y,outcome(p,'after'),17,NEW,True)
    line(624,947,624,1161)
    text(660,961,'高速后轮过沿净空  /  mm',21,INK,True)
    text(660,996,'新起点中两版均达标的高速组，取每趟第 2、3 级中较小的净空后求均值。',16,DIM)
    labels = ('无扰动','仅感知','仅进深','高度和进深','叠加感知')
    for i,((suite,_),label) in enumerate(zip(SUITES[:5],labels,strict=True)):
        g = data[suite]['bands']['fast']
        x = 757+i*209
        text(x,1038,label,17,INK,True,'center')
        paired(x,1084,g,EDGE,2,18)
        text(x,1134,f"共同达标   {g['shared_hit']} / {g['trials']}",16,DIM,align='center')
    line(34,1176,W-34,1176)
    text(40,1210,'新起点五组共用相同速度和起距。仅进深变化组保持每级 50 mm，进深与变高度组一致。叠加感知扰动包括深度噪声、丢帧及惯性测量误差。',16,DIM)
    text(40,1252,f'#{anchor} 两行固定原台阶尺寸，起点偏移 ±20 mm，车速偏移 ±0.008 m/s。卡阶表示仿真正常结束、车身未触地，且至少有一个轮子未通过全部台阶。',16,DIM)
    text(40,1294,'后轮冲量累计四级台沿处轮心过沿前的向上接触分量。均速测量区间从首级前 25 cm 到末级后 25 cm，按实际台阶进深计算距离。',16,DIM)
    dest = out/'transfer.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    print(plot(parser.parse_args().out))
