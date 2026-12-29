"""Render the preregistered results from disk. No fitting or rollout."""
from .pivot_eval import ARMS,check,read
from .span_tables import table

NAMES=['Pivot','本轮规则','Lever','上轮规则','直接预测','固定动作 2','Span','保持参考',
       '训练前','去区间收益','强制全开','去记忆','去预览','去恢复与接近','去预压与飞行',
       '去空中轮速','去预测停车','手写反馈','手写反馈加学习偏置','另一收益头']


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
        p=f"{a['holm']:.4g}" if k!='pivot' else '—'
        lo,hi=a['rate']['ci']
        parts=b['outcomes']
        c.append([names[k],s['test'][k]['success'],s['stress'][k]['success'],a['success'],
                  g.get('collision',0),parts.get('F_foot',0),parts.get('R_foot',0),parts.get('R_calf',0),b['missed'],
                  g.get('fallen',0),f"{g.get('veto',0)} / {g.get('unstopped',0)}",
                  f"{a['wins']} / {a['losses']}",f"{100*lo:+.2f} 至 {100*hi:+.2f}",p])
        if k=='pivot':continue
        q=a['common'];j=q['joules']
        lo,hi=j['ci']
        energy.append([names[k],j['n'],f"{j['pivot']:.1f}",f"{j['other']:.1f}",f"{100*j['delta']/j['other']:+.2f}%",
                       f"{lo:+.1f} 至 {hi:+.1f}",f"{q['t']['delta']*1000:+.1f}",f"{q['peakW']['delta']:+.1f}",
                       f"{q['peak']['delta']:+.3f}",f"{q['gap']['delta']*1000:+.2f}"])
    result['main']=table(['方案','常规','加压','全过','碰撞','前足','后足','后小腿','未触发','翻倒','停 / 未稳','胜 / 负','差值区间 pp','校正 p'],c)
    result['energy']=table(['对照','共同完成','Pivot J','对照 J','变化','Δ J 区间','Δ ms','Δ 峰功率 W','Δ 倾角 °','Δ 净空 mm'],energy)
    c=[]
    for k,n in zip(['single','triple','chain','rough','beat'],['11 cm 单障','短间距三连','长间距三连','起伏四连','双频子集']):
        g=s['groups'][k]
        c.append([n,g['pivot']['n'],*[g[a]['success'] for a in ARMS[:7]]])
    result['groups']=table(['分组','路线',*NAMES[:7]],c)
    c=[]
    for k,title in [('brake','单障'),('pair_stop','过一停二'),('old_brake','历史单障'),('old_pair_stop','历史过一停二')]:
        for m,v in r['brakes'][k].items():
            g=v['states'];gap=v['minGap']
            c.append([title+' · '+names[m],v['n'],v['passed'],v['chosen'],v['chosenGood'],
                      f"{gap*1000:.1f}" if gap is not None else '—',g.get('fallen',0),
                      sum(j for key,j in g.items() if key.endswith(('_calf','_foot')))])
    result['brake']=table(['工况','总数','严格停稳','预测停车','预测停且合格','合格最小余量 mm','翻倒','足或小腿碰撞'],c)
    result['history']=table(['历史组','样本','Pivot','Lever','新增通过','新增失败'],
        [[label,v['n'],v['pivot'],v['lever'],v['wins'],v['losses']] for label,v in
         zip(['Lever','Span','Prism','Vault','Keel','更早路线'],r['history'].values(),strict=True)])
    c=[]
    for k,n in [('first','预压起'),('next','下一障可见后'),('all','合计')]:
        v=r['probe'][k]
        c.append([n,v['n'],v['hold']['fast'],v['ungated']['fast'],v['actual']['fast'],v['upper'],
                  f"{len(v['winVsHold'])} / {len(v['lossVsHold'])}",
                  f"{len(v['winVsFeedback'])} / {len(v['lossVsFeedback'])}",
                  f"{v['signCorrect']} / {v['different']}",f"{v['estimatedMAE']:.4f}",f"{v['zeroMAE']:.4f}"])
    result['probe']=table(['区间','匹配','保持','逐拍','最终','两端上限','比保持胜 / 负','比逐拍胜 / 负','符号正确 / 异结局','预测误差','零预测误差'],c)
    result['movement']=table(['区间','路线','区间数','整段保持','有修正','时变','调轮速','调转向差'],
        [[n,*[r['movement'][k][p] for p in ('nScenes','n','hold','active','varying','wheelTrim','steer')]]
         for k,n in [('first','预压起'),('next','下一障可见后')]])
    result['prior']=table(['旧失败','条数','越过原撞障','整程通过','仍有未触发','新结局'],
        [[name,v['n'],v['local'] if k not in ('stop','fall') else '—',v['whole'],v['remainingMiss'],
          '、'.join(m+' '+str(i) for m,i in v['outcomes'].items())]
         for k,name in [('missed','未触发'),('front','前足'),('rear','后足'),('calf','小腿'),('fall','翻倒'),('stop','停车')]
         for v in [r['prior'][k]]])
    return result


if __name__=='__main__':
    for heading,value in render().items():print('### '+heading+'\n\n'+value+'\n')
