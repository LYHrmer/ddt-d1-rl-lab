"""Plot measured runtime and paired D1 policy scores from OUT/report.json."""
import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .robust_plot import ERROR, HIT, STRICT, MODES, fmt, values
from .split_plot import DIM, FONT, GRID, INK, NEW, OLD

SUITES = (('clean','标准台阶'), ('sensor','仅感知扰动'), ('depth','仅进深变化'),
          ('terrain','高度和进深变化'), ('combined','综合扰动'))
SETS = (('common','上轮工况'), ('fresh','新工况'))
W, H = 1640, 1240


def timing_rows(report):
    """Never extrapolate a short benchmark to a whole training run."""
    rows = report['timings']
    if [r['scope'] for r in rows] != ['equal', 'equal', 'workflow', 'workflow']:
        raise ValueError('Expected two equal-work probes and two workflow timings')
    for row in rows:
        a,b = row['before_s'],row['after_s']
        if not all(type(t) in (int,float) and math.isfinite(t) and t>0 for t in (a,b)):
            raise ValueError('Expected positive, finite durations')
        n,m = row['before_n'],row['after_n']
        if not all(type(k) is int and k>0 for k in (n,m)):
            raise ValueError('Invalid rollout counts')
        if row['scope']=='equal' and n!=m:
            raise ValueError('Equal-work timings need the same number of rollouts')
        yield row, a/b, 100.*(a-b)/a


def score_rows(report):
    for name,label in SETS:
        for suite,condition in SUITES:
            g = report['scores'][name][suite]
            fast = g['bands']['fast']
            active = values(g,'active_pass')
            hit,strict = values(g,HIT),values(g,STRICT)
            for j,mode in enumerate(MODES):
                if not (0<=strict[j]<=hit[j]<=active[j]<=g['trials'] and
                        0<=fast['shared_hit']<=g['shared_hit']<=hit[j] and
                        fast['shared_hit']<=fast[mode][HIT]<=fast['trials']<=g['trials']):
                    raise ValueError(f'Inconsistent paired counts for {name}/{suite}')
            yield (label,condition,g['trials'],g['shared_hit'],fast['shared_hit'],fast['trials'],
                   (active,hit,strict,values(g,ERROR),values(fast,'rear2_edge_mm'),values(fast,'rear3_edge_mm')))


def plot(out):
    out = Path(out)
    report = json.loads((out/'report.json').read_text())
    times, scores = list(timing_rows(report)),list(score_rows(report))
    names = {f.name for f in mpl.font_manager.fontManager.ttflist}
    font = next(k for k in FONT if k in names)
    fig = plt.figure(figsize=(W/100,H/100),dpi=150,facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W),ylim=(H,0))
    ax.axis('off')

    def text(x,y,label,size=18,color=INK,bold=False,align='left',number=False):
        ax.text(x,y,label,fontsize=.72*size,color=color,va='center',ha=align,
                family='DejaVu Sans' if number else font,
                weight=(700 if bold else 400) if number else (600 if bold else 300))

    def rule(x,y,u,v,color=GRID):
        ax.plot([x,u],[y,v],color=color,lw=.9,solid_capstyle='butt',zorder=1)

    def rect(x,y,w,h,color):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor='none',zorder=0))

    def pair(x,y,ab,digits=0):
        text(x-14,y,fmt(ab[0],digits),18,OLD,False,'right',True)
        text(x,y,'→',16,DIM,False,'center')
        text(x+14,y,fmt(ab[1],digits),18,NEW,True,'left',True)

    def section(y,n,title,note):
        text(40,y,n,21,NEW,True,number=True)
        text(90,y,title,23,INK,True)
        text(W-40,y,note,17,DIM,align='right')

    rect(0,0,W,90,INK)
    text(40,44,'D1   /   训练提速与四级台阶复测',32,'white',True)
    heading = 'Mac CPU    /    MuJoCo 仿真'
    if 'refit_and_common_s' in report:
        a,b = report['refit_and_common_s'],report['fit_and_common_s']
        heading += f'    /    同机复测含选模和原工况评估    {a:.2f} s → {b:.2f} s'
    text(W-40,44,heading,18,'#daebf4',align='right')
    section(133,'01','训练与评估耗时','前两行固定仿真趟数，后两行包含样本数量与评估流程的变化。')
    rect(34,163,W-68,44,'#edf3f7')
    for x,title in ((124,'对比范围'), (366,'仿真趟数'), (621,'耗时 / 秒'),
                    (1027,'耗时对比 · 每行独立刻度'), (1360,'耗时变化'), (1529,'提速倍数')):
        text(x,185,title,17,INK,True,'center')
    for i,(r,ratio,saving) in enumerate(times):
        y = 237+i*56+(10 if i>=2 else 0)
        if i==2:
            rule(34,y-33,W-34,y-33,'#abc1cd')
        text(54,y,r['label'],19,INK,True)
        pair(366,y,(r['before_n'],r['after_n']))
        a,b = r['before_s'],r['after_s']
        pair(621,y,(a,b),2)
        for k,(value,color) in enumerate(((a,OLD),(b,NEW))):
            rect(805,y-12+k*14,446*value/max(a,b),10,color)
        direction = '减少' if saving>0 else '增加' if saving<0 else '持平'
        tone = NEW if saving>0 else OLD if saving<0 else DIM
        change = f'{direction} {abs(saving):.1f}%' if saving else direction
        text(1360,y,change,18,tone,True,'center')
        text(1529,y,f'{ratio:.2f}×',21,tone,True,'center',True)
        if i!=1:
            rule(34,y+28,W-34,y+28)
    common = sum(r[2] for r in scores[:len(SUITES)])
    archived = report.get('reused',0)
    text(40,474,f'策略训练不含选模，上轮用时来自训练日志。配对评估覆盖原 {common} 组，复用 {archived} 组已核验对照。每对训练样本计两趟。',17,DIM)
    for x,label,color in ((1324,'上轮',OLD),(1472,'本轮',NEW)):
        rect(x,468,35,11,color)
        text(x+46,474,label,18,color,True)

    total = sum(r[2] for r in scores)
    section(529,'02','相同工况下的策略表现',f'{total:,} 组配对   /   组内固定指令、起点、地形与传感器随机序列')
    rect(34,564,W-68,66,'#edf3f7')
    for x,title,unit in ((169,'工况','配对测试'),(332,'总数','组'),(447,'主动越阶','并停稳 / 组'),
                         (602,'达标数','均速 ±10%'),(755,'严格达标','均速 ±5%'),
                         (884,'共同达标','组'),(1036,'均速绝对误差','相对指令 / %'),
                         (1198,'高速达标','共同 / 总数'),(1358,'高速后轮净空','第二级 / mm'),
                         (1520,'高速后轮净空','第三级 / mm')):
        text(x,583,title,17,INK,True,'center')
        text(x,612,unit,16,DIM,align='center')
    for i,(label,condition,n,shared,high,fast,pairs) in enumerate(scores):
        y = 654+i*48+(12 if i>=5 else 0)
        if i%5==0:
            rect(34,y-24,100,240,'#e5f4f2' if i else '#f1f5f8')
            text(84,y+96,label,18,INK,True,'center')
            rule(34,y-24,W-34,y-24)
        else:
            rule(134,y-24,W-34,y-24)
        if i%5==0 or i%5==4:
            rect(134,y-23,W-168,46,'#f0f8f7')
        text(146,y,condition,17,INK,True)
        for x,value in ((332,str(n)),(884,str(shared)),(1198,f'{high} / {fast}')):
            text(x,y,value,17,DIM,False,'center',True)
        for x,ab,digits in zip((447,602,755,1036,1358,1520),pairs,(0,0,0,2,2,2),strict=True):
            pair(x,y,ab,digits)
        if i%5==4:
            rule(34,y+24,W-34,y+24)
    for x in (375,828,1130,1268):
        rule(x,568,x,1122)
    text(40,1153,'标准台阶每级高 5 cm。达标要求四轮逐级主动越过、驶离并停稳，且越阶均速在指定容差内。综合扰动同时改变高度、进深与感知。',17,DIM)
    text(40,1195,'误差取两版共同达标的配对均值。高速净空取其中 0.75–0.80 m/s 的配对，按后轮轮心过沿时的净空求均值。横线表示没有可比样本。',17,DIM)
    dest = out/'efficient.png'
    try:
        fig.savefig(dest)
    finally:
        plt.close(fig)
    return dest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    print(plot(parser.parse_args().out))
