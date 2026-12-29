"""Render the preregistered results from disk. No fitting or rollout."""
from .cedar_eval import ARMS,check,read
from .span_tables import table

NAMES=['Cedar','调优固定反馈','Pivot','Pivot 规则','Lever','直接预测','固定动作 2','Span',
       '训练前','短回报','清空记忆','冻结干预门','强制全开','关闭运动门','直接叠加','前后绑定',
       '去预览','去起跳修正','去恢复修正','去起跳与收腿修正','去自主制动','去空中轮速']


def render():
    check()
    s=read('summary')
    r=read('review')
    names=dict(zip(ARMS,NAMES,strict=True),fixed_ramp='旧斜坡')
    result={}
    c=[]
    energy=[]
    for k in ARMS:
        a=s['all'][k];g=a['states']
        b=r['groups']['all'][k]
        p=f"{a['holm']:.4g}" if k!='cedar' else '—'
        lo,hi=a['rate']['ci']
        parts=b['outcomes']
        c.append([names[k],s['test'][k]['success'],s['stress'][k]['success'],a['success'],
                  g.get('collision',0),parts.get('F_foot',0),parts.get('R_foot',0),parts.get('R_calf',0),b['missed'],
                  g.get('fallen',0),f"{g.get('veto',0)} / {g.get('unstopped',0)}",
                  f"{a['wins']} / {a['losses']}",f"{100*lo:+.2f} 至 {100*hi:+.2f}",p])
        if k=='cedar':continue
        q=a['common'];j=q['joules']
        lo,hi=j['ci']
        energy.append([names[k],j['n'],f"{j['cedar']:.1f}",f"{j['other']:.1f}",f"{100*j['delta']/j['other']:+.2f}%",
                       f"{lo:+.1f} 至 {hi:+.1f}",f"{q['t']['delta']*1000:+.1f}",f"{q['peakW']['delta']:+.1f}",
                       f"{q['peak']['delta']:+.3f}",f"{q['gap']['delta']*1000:+.2f}"])
    result['main']=table(['方案','常规','加压','全过','碰撞','前足','后足','后小腿','未触发','翻倒','停 / 未稳','胜 / 负','差值区间 pp','校正 p'],c)
    result['energy']=table(['对照','共同完成','Cedar J','对照 J','变化','Δ J 区间','Δ ms','Δ 峰功率 W','Δ 倾角 °','Δ 净空 mm'],energy)
    c=[]
    for k,n in zip(['single','triple','chain','rough','beat'],['11 cm 单障','短间距三连','长间距三连','起伏四连','双频子集']):
        g=s['groups'][k]
        c.append([n,g['cedar']['n'],*[g[a]['success'] for a in ARMS[:7]]])
    result['groups']=table(['分组','路线',*NAMES[:7]],c)
    c=[]
    for k,title in [('brake','单障'),('pair_stop','过一停二'),('old_brake','历史单障'),('old_pair_stop','历史过一停二')]:
        for m,v in r['brakes'][k].items():
            g=v['states'];gap=v['minGap']
            c.append([title+' · '+names[m],v['n'],v['passed'],v['chosen'],v['chosenGood'],
                      f"{gap*1000:.1f}" if gap is not None else '—',g.get('fallen',0),
                      sum(j for key,j in g.items() if key.endswith(('_calf','_foot')))])
    result['brake']=table(['工况','总数','严格停稳','预测停车','预测停且合格','合格最小余量 mm','翻倒','足或小腿碰撞'],c)
    result['history']=table(['历史组','样本','Cedar','Pivot','新增通过','新增失败'],
        [[label,v['n'],v['cedar'],v['pivot'],v['wins'],v['losses']] for label,v in
         zip(['Pivot','Lever','Span','Prism','Vault','Keel','更早路线'],r['history'].values(),strict=True)])
    a=r['authority']
    result['drive']=table(['控制','请求','屏蔽','新目标','预计越界','有后续拍','首脉冲改变','五脉冲内改变','达到 1%','达到 5%','伺服饱和次数'],
        [[n,*[v[t] for t in ('requested','suppressed','targets','outside','delayed','first','any','onePct','fivePct','saturated')]]
          for n,v in [('Cedar',a['cedar']['total']),('直接叠加',a['additive']['total'])]+
          [(s,a['cedar']['byJoint'][j]) for j,s in [('front_thigh','前大腿'),('rear_thigh','后大腿'),
            ('front_knee','前膝'),('rear_knee','后膝'),('front_wheel','前轮'),('rear_wheel','后轮')]]])
    result['gates']=table(['状态','总拍','运动门关','有目标修正','可见且有修正'],
        [[n,*r['groups']['all']['cedar']['usage']['stages'][k]] for k,n in
         [('cruise','接近'),('load','预压'),('push','发力'),('tuck','收腿'),('extend','伸展'),('recover','恢复'),('brake','制动')]])
    result['probe']=table(['同前缀干预','高速完成','拍数','有效输出拍','切换路线','Cedar 胜 / 负'],
        [[n,v['fast'],v['ticks'],v['active'],v['switched'],
          '—' if k=='actual' else f"{len(v['wins'])} / {len(v['losses'])}"]
         for k,n in [('hold','关门'),('open','全开'),('actual','逐拍')] for v in [r['probe'][k]]])
    result['prior']=table(['旧失败','条数','越过原撞障','整程通过','仍有未触发','新结局'],
        [[name,v['n'],v['local'] if k not in ('stop','fall') else '—',v['whole'],v['remainingMiss'],
          '、'.join(m+' '+str(i) for m,i in v['outcomes'].items())]
         for k,name in [('missed','未触发'),('front','前足'),('rear','后足'),('calf','小腿'),('fall','翻倒'),('stop','停车')]
         for v in [r['prior'][k]]])
    return result


if __name__=='__main__':
    for heading,value in render().items():print('### '+heading+'\n\n'+value+'\n')
