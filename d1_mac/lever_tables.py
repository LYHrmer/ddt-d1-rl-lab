"""Render tables from sealed outcomes, without launching the simulator."""
from .lever_eval import ARMS,check,read
from .span_tables import table

NAMES=['Lever','本轮调优规则','Span','上轮调优规则','固定动作 2','直接预测','动作差模板',
       '长程训练前','去恢复','去下一跳','去后足','去后小腿','去能耗','去预测停车',
       '去整程成功','去未触发碰撞','去次障后足']


def render():
    check()
    s=read('summary')
    r=read('review')
    d=read('diagnostics')
    names=dict(zip(ARMS,NAMES,strict=True))
    result={}
    c=[]
    energy=[]
    for k in ARMS:
        a=s['all'][k]
        g=a['states']
        b=r['groups']['all']['arms'][k]
        p=f"{a['holm']:.4g}" if k!='lever' else '—'
        lo,hi=a['rate']['ci']
        parts=b['outcomes']
        c.append([names[k],s['test'][k]['success'],s['stress'][k]['success'],a['success'],
                  g.get('collision',0),parts.get('R_foot',0),parts.get('R_calf',0),b['missed'],
                  g.get('fallen',0),f"{g.get('veto',0)} / {g.get('unstopped',0)}",
                  f"{a['wins']} / {a['losses']}",f"{100*lo:+.2f} 至 {100*hi:+.2f}",p])
        if k=='lever':continue
        q=a['common'];j=q['joules']
        lo,hi=j['ci']
        energy.append([names[k],j['n'],f"{j['lever']:.1f}",f"{j['other']:.1f}",f"{100*j['delta']/j['other']:+.2f}%",
                       f"{lo:+.1f} 至 {hi:+.1f}",f"{q['t']['delta']*1000:+.1f}",f"{q['peakW']['delta']:+.1f}",
                       f"{q['peak']['delta']:+.3f}",f"{q['gap']['delta']*1000:+.2f}"])
    result['main']=table(['方案','常规','加压','全过','碰撞','后足','后小腿','未触发','翻倒','停 / 未稳','胜 / 负','差值区间 pp','校正 p'],c)
    result['energy']=table(['对照','共同完成','Lever J','对照 J','变化','Δ J 区间','Δ ms','Δ 峰功率 W','Δ 倾角 °','Δ 净空 mm'],energy)
    c=[]
    for k,n in zip(['single','triple','chain','rough','beat'],['11 cm 单障','短间距三连','长间距三连','起伏四连','双频子集']):
        g=s['groups'][k]
        c.append([n,g['lever']['n'],*[g[a]['success'] for a in ARMS[:7]]])
    result['groups']=table(['分组','路线',*NAMES[:7]],c)
    c=[]
    for k,n in [('all','新集'),('beat','新集双频'),('archive','上轮路线')]:
        for tag,label in [('foot','后足'),('calf','后小腿')]:
            g=r['groups'][k]['warnings'][tag]
            for part,title in [('lower','校准下界'),('mean','均值'),('risk','风险概率')]:
                v=g[part]
                c.append([n+' · '+label+' · '+title,g['n'],g['low'],v['fn'],v['fp'],g['hits'],v['contactMiss']])
    result['calf']=table(['路线与预警方式','可评分','低于 20 mm','漏报','误报','撞障','撞障漏报'],c)
    c=[]
    for k,title in [('brake','单障'),('pair_stop','过一停二'),('old_brake','历史单障'),('old_pair_stop','历史过一停二')]:
        for m,v in r['brakes'][k].items():
            g=v['states'];gap=v['minGap']
            c.append([title+' · '+names[m],v['n'],v['strict'],v['chosen'],v['chosenGood'],
                      f"{gap*1000:.1f}" if gap is not None else '—',g.get('fallen',0),
                      sum(j for key,j in g.items() if key.endswith(('_calf','_foot')))])
    result['brake']=table(['工况','总数','严格停稳','预测停车','预测停且合格','合格最小余量 mm','翻倒','足或小腿碰撞'],c)
    result['history']=table(['历史组','样本','Lever','Span','新增通过','新增失败'],
        [[label,v['n'],v['lever'],v['span'],v['wins'],v['losses']] for label,v in
         zip(['Span','Prism','Vault','Keel','更早路线'],r['history'].values(),strict=True)])
    c=[]
    p=r['probe']
    for k,title in [('lever','Lever'),('direct','直接预测'),('template','动作差模板'),('rule','调优规则'),('base','动作 0')]:
        v=p['selection'][k]
        c.append([title,v['fast'],v['launches'],v['states'].get('collision',0),
                  *(v['usage'].get(str(i),0) for i in range(7))])
    result['probe']=table(['选择器','全过','启动第二跳','碰撞',*range(7)],c)
    fields=['前足 mm','后足 mm','后小腿 mm','恢复代价','启动下一跳','整程通过','危险终止',
            '模拟电耗 J','后足过低','后小腿过低','启动时间 ms','启动速度 m/s','次障后足 mm','未触发碰撞']
    c=[]
    for label,(k,v) in zip(fields,p['contrasts'].items(),strict=True):
        scale=1000 if label.endswith((' mm',' ms')) else 1
        vals=[f"{v['mae'][m]*scale:.4f}" for m in ('lever','direct','template','zero')]
        lo,hi=v['ci']['template']
        c.append([label,v['n'],v['pairs'],*vals,f'{lo*scale:+.4f} 至 {hi*scale:+.4f}'])
    result['contrast']=table(['比较量','前缀','有效对','Lever','直接','模板','零变化','Lever 减模板区间'],c)
    c=[]
    for k,v in d['ranking'].items():
        c.append([k,v['n'],v['pairs'],*[f"{100*a:.1f}%" for a in v['accuracy'].values()]])
    result['ranking']=table(['变化方向','前缀','有效对','Lever','直接','模板'],c)
    return result


if __name__=='__main__':
    for heading,value in render().items():print('### '+heading+'\n\n'+value+'\n')
