"""Regenerate the numerical Markdown tables without re-running the robot."""
from .span_eval import ARMS,check,read
import numpy as np

NAMES=['Span','调优固定规则','Prism','上轮固定规则','去空中决策','只在接近时决策','去轨迹评分',
       '去双障等评分','去预测停车','去电耗评分','去后小腿评分','长程训练前','去触发提前量']


def table(header,rows):
    def line(x):return '| '+' | '.join(map(str,x))+' |'
    return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1)),*map(line,rows)])


def render():
    check()
    s=read('summary')
    r=read('review')
    d=read('diagnostics')
    names=dict(zip(ARMS,NAMES,strict=True))
    c=[]
    energy=[]
    for k in ARMS:
        a=s['all'][k];g=a['states']
        p=f"{a['holm']:.4g}" if k!='span' else '—'
        lo,hi=a['rate']['ci']
        c.append([names[k],s['test'][k]['success'],s['stress'][k]['success'],a['success'],g.get('collision',0),
                  r['groups']['all']['arms'][k]['missed'],g.get('fallen',0),
                  f"{g.get('veto',0)} / {g.get('unstopped',0)}",f"{a['wins']} / {a['losses']}",
                  f"{100*lo:+.2f} 至 {100*hi:+.2f}",p])
        if k=='span':continue
        q=a['common'];j=q['joules']
        lo,hi=j['ci']
        energy.append([names[k],j['n'],f"{j['span']:.1f}",f"{j['other']:.1f}",f"{100*j['delta']/j['other']:+.2f}%",
                       f"{lo:+.1f} 至 {hi:+.1f}",f"{q['t']['delta']*1000:+.1f}",f"{q['peakW']['delta']:+.1f}",
                       f"{q['peak']['delta']:+.3f}",f"{q['gap']['delta']*1000:+.2f}"])
    result={}
    result['main']=table(['方案','常规','加压','全程高速','碰撞','未起跳碰撞','翻倒','停车 / 未停稳','胜 / 负','差值区间 pp','校正 p'],c)
    result['energy']=table(['对照','共同完成','Span J','对照 J','变化','Δ J 区间','Δ ms','Δ 峰功率 W','Δ 倾角 °','Δ 净空 mm'],energy)
    c=[]
    for k,n in zip(['single','triple','chain','rough','beat'],['11 cm 单障','短间距三连','长间距三连','起伏四连','双频子集']):
        g=s['groups'][k]
        c.append([n,g['span']['n'],*[g[a]['success'] for a in ARMS[:6]]])
    result['groups']=table(['分组','路线',*NAMES[:6]],c)
    c=[]
    for k,n in [('all','新集'),('beat','新集双频'),('archive','上轮路线')]:
        g=r['groups'][k]['calf']
        for label,values in zip(['早期下界','空中校准下界','空中风险概率'],d['groups'][k]['confusion'].values()):
            c.append([n+' · '+label,g['n'],g['under20mm'],values['miss'],values['falseAlarm'],values['missedContacts']])
    result['calf']=table(['时点与预警方式','可评分','低于 20 mm','漏报','误报','实际碰撞漏报'],c)
    c=[]
    for k,title in [('brake','单障'),('pair_stop','过一停二'),('old_brake','历史单障')]:
        for m,v in r['brakes'][k].items():
            g=v['states'];gap=v['minMargin']
            c.append([title+' · '+names[m],v['n'],v['strict'],v['policyStops'],v['policySafe'],
                      f"{gap*1000:.1f}" if gap is not None else '—',g.get('fallen',0),
                      sum(j for key,j in g.items() if key.endswith(('_calf','_foot')))])
    result['brake']=table(['工况','总数','严格停稳','选 6 号','选 6 号且合格','成功中最小余量 mm','翻倒','足或小腿碰撞'],c)
    result['history']=table(['历史组','样本','Span','Prism','新增通过','新增失败'],
        [[label,v['n'],v['span'],v['prism'],v['wins'],v['losses']] for label,v in
         zip(['Prism','Vault','Keel','更早路线'],r['archive'].values())])
    p=r['probe'];metrics=p['metrics']
    fields=[('pitch','俯仰角 rad',[1]),('speed','前速 m/s',[6]),('frontKnees','前膝 rad',[10,14]),
            ('rearKnees','后膝 rad',[18,22]),('wheels','轮速 rad/s',[11,15,19,23])]
    c=[]
    for key,title in [('near','0.12–0.48'),('middle','0.60–1.44'),('far','1.56–2.88')]:
        for tag,label,cols in fields:
            vals=[float(np.mean(np.take(metrics[t][key]['mae'],cols))) for t in
                  ('actual','persistence','forecastChange','zeroChange')]
            ref=d['change'][key][tag]
            assert np.isclose(ref['network'],vals[2],rtol=1.e-5)
            c.append([title+' · '+label,metrics['actual'][key]['n'],*[f'{v:.4f}' for v in vals],
                      f"{ref['template']:.4f}",ref['contexts']])
    result['forecast']=table(['窗口 s · 量','观测帧','预测','保持当前值','动作差预测','假设无差','分阶段模板','动作差前缀数'],c)
    result['probe']=table(['决策起点','可分支','所选动作成功','动作 0 成功','事后上限'],
          [[label,v['n'],v['fast'],v['base'],v['best']] for label,v in
           zip(['总计','空中','恢复','首障接近','第二障接近'],p['selection'].values())])
    return result


if __name__=='__main__':
    for heading,value in render().items():print('### '+heading+'\n\n'+value+'\n')
