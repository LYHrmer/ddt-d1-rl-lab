"""Render a paired Chinese scorecard for the D1 uncertainty audit."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .transfer_plot import outcome
from .robust_plot import GAIN, LOSS, HIT, STRICT, REAR, ERROR, fmt, values
from .split_plot import FONT, INK, DIM, GRID, NEW, OLD

SUITES = (
    ('clean', '无扰动'), ('sensor', '仅感知扰动'), ('depth', '仅进深变化'),
    ('terrain', '高度和进深变化'), ('combined', '叠加感知扰动'),
    ('local_fixed', '原感知噪声序列'), ('local_random', '新感知噪声序列'),
    ('prior_clean', '上轮标准台阶'), ('prior_terrain', '上轮不规则台阶'),
    ('prior_combined', '上轮综合扰动'), ('old_combined', '早期综合扰动'),
    ('local_6082', '#6082 附近综合扰动'),
)
W, H = 1740, 1335


def result(pair, mode):
    if int(pair[mode+'_term']):
        return '提前终止'
    return outcome(pair, mode)


def plot(out):
    out = Path(out)
    data = json.loads((out/'summary.json').read_text())
    with (out/'pairs.csv').open(newline='') as f:
        pairs = list(csv.DictReader(f))
    holdout = 'first_id' in data
    anchor = None if holdout else int(data['anchor'])
    suites = SUITES[:5] if holdout else SUITES
    dy = 386 if holdout else 0
    originals = {(r['suite'], int(r['case'])):r for r in pairs}
    if sum(data[s]['trials'] for s,_ in suites) != data['trials'] or len(pairs) != data['trials']:
        raise ValueError('Inconsistent paired trial counts')
    font = next(k for k in FONT if k in {f.name for f in mpl.font_manager.fontManager.ttflist})
    fig = plt.figure(figsize=(W/100,(H-dy)/100), dpi=150, facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W), ylim=(H-dy,0))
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
        if key == 'third':
            left,right = (len(group[m]['uncrossed_third_ids']) for m in ('before','after'))
        else:
            left,right = values(group,key)
        text(x-14,y,fmt(left,digits),px,OLD,False,'right',True)
        text(x,y,'→',px-1,DIM,align='center')
        text(x+14,y,fmt(right,digits),px,NEW,True,'left',True)

    title = '独立测试' if holdout else '回归测试'
    text(40,48,f'D1  /  第三级越阶与车速跟踪 · {title}',32,INK,True)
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
                         (1014,'未过第三级','组'), (1120,'共同达标','组'), (1263,'后轮向上冲量','N·s'),
                         (1443,'均速绝对误差','相对指令 / %'), (1616,'三级后轮冲量','N·s')):
        text(x,157,label,18,INK,True,'center')
        text(x,191,note,15,DIM,align='center')

    scale = max([1]+[abs(data[s]['after'][HIT]-data[s]['before'][HIT]) for s,_ in suites])
    y = 239
    sections = {0:('新起点' if holdout else '校准批次',5), 5:(f'#{anchor}',2), 7:('历史回归',5)}
    for i,(suite,title) in enumerate(suites):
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
        for x,k,d in ((449,'active_pass',0),(590,HIT,0),(891,STRICT,0),(1014,'third',0),
                      (1263,REAR,2),(1443,ERROR,2),(1616,'rear3_upward_impulse_ns',2)):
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
    text(40,894-dy,'达标要求四轮逐级主动越过、驶离并停稳，且越阶均速偏差在容差内。右侧三列取两版均达标（±10%）的配对均值，横线代表没有共同达标样本。',16,DIM)
    line(34,926-dy,W-34,926-dy)
    if holdout:
        text(40,961-dy,'独立样本设计',21,INK,True)
        text(40,1004-dy,'#6556–6651 共 96 组指令与起点，每组测试 5 种条件。',17,INK)
        text(40,1048-dy,'新旧策略均重新仿真，未复用历史分数。',17,INK)
        text(40,1092-dy,'低速、中速、高速和历史敏感速度区间各 24 组。',17,INK)
        text(40,1136-dy,'这批样本未用于训练、选模或动作校准。',17,INK)
    else:
        text(40,961-dy,'综合扰动下的历史失败工况',21,INK,True)
        text(40,996-dy,'同一组内保留原地形与传感器随机序列，显示越阶均速偏差',16,DIM)
        for i,case in enumerate((anchor, 6300, 6083)):
            p = originals['old_combined' if case == 6083 else 'prior_combined', case]
            y = 1038-dy+48*i
            text(40,y,f"#{case}   {float(p['speed']):.3f} m/s",17,INK,True)
            text(370,y,result(p,'before'),17,OLD,align='right')
            text(392,y,'→',16,DIM,align='center')
            text(414,y,result(p,'after'),17,NEW,True)
    line(624,947-dy,624,1161-dy)
    text(660,961-dy,'高速后轮过沿净空  /  mm',21,INK,True)
    text(660,998-dy,'本批次的 0.75 至 0.80 m/s 高速组，按两版均达标的趟次分别计算第二级和第三级均值。',16,DIM)
    labels = ('无扰动','仅感知','仅进深','高度和进深','叠加感知')
    text(660,1080-dy,'第二级',17,INK,True)
    text(660,1115-dy,'第三级',17,INK,True)
    for i,((suite,_),label) in enumerate(zip(SUITES[:5],labels,strict=True)):
        g = data[suite]['bands']['fast']
        x = 823+i*193
        text(x,1038-dy,label,17,INK,True,'center')
        paired(x,1080-dy,g,'rear2_edge_mm',2,17)
        paired(x,1115-dy,g,'rear3_edge_mm',2,17)
        text(x,1150-dy,f"共同达标   {g['shared_hit']} / {g['trials']}",15,DIM,align='center')
    line(34,1176-dy,W-34,1176-dy)
    text(40,1210-dy,'前五组共用相同速度和起距。仅进深变化组保持每级 50 mm，进深与变高度组一致。叠加感知扰动包括深度噪声、丢帧及惯性测量误差。',16,DIM)
    note = ('独立组使用不同起点、指令和随机序列。' if holdout else
            f'#{anchor} 两行固定原台阶尺寸，起点偏移 ±20 mm，车速偏移 ±0.008 m/s。')
    text(40,1252-dy,note+'未过第三级指首个未能四轮通过的台阶是第三级，包括卡阶和提前终止。',16,DIM)
    text(40,1294-dy,'冲量累计轮心过沿前的台沿向上接触分量，分别列出四级总量和第三级的量。均速测量区间从首级前 25 cm 到末级后 25 cm，按实际台阶进深计算距离。',16,DIM)
    dest = out/'confidence.png'
    fig.savefig(dest)
    plt.close(fig)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    print(plot(parser.parse_args().out))
