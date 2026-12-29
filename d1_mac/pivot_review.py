"""Attribution after the sealed evaluation. Never used as a controller input."""
from collections import Counter
import numpy as np
from .pivot_eval import check,read,save,previous,ARMS,beat
from .span_review import type_of,missed
from .span_stop import stopped
from .vault_review import resolved
from .axis_eval import compare
from .pivot_gate import advantage


def paired(rows):
    rows=[r for r in rows if 'runs' in r]
    keep,full,actual=zip(*(r['runs'] for r in rows))
    def stats(g):
        return dict(fast=sum(r['fast'] for r in g),active=sum(r['active']>0 for r in g),
                    outcomes=Counter(type_of(r) for r in g))
    won=[];lost=[];recovered=[];missed_opportunity=[]
    for row,(a,b,c) in zip(rows,(r['runs'] for r in rows)):
        if a['fast']!=c['fast']:(won if c['fast'] else lost).append(row['name'])
        if b['fast']!=c['fast']:(recovered if c['fast'] else missed_opportunity).append(row['name'])
    different=[r for r in rows if r['runs'][0]['fast']!=r['runs'][1]['fast']]
    correct=sum((r['adv']>0)==r['runs'][1]['fast'] for r in different)
    crit=np.array([r['adv'] for r in rows])
    y=np.array([advantage(r) for r in rows])
    return dict(n=len(rows),different=len(different),signCorrect=correct,
        estimatedMAE=float(np.mean(abs(crit-y))),zeroMAE=float(np.mean(abs(y))),
        hold=stats(keep),ungated=stats(full),actual=stats(actual),
        winVsHold=won,lossVsHold=lost,winVsFeedback=recovered,lossVsFeedback=missed_opportunity,
        upper=sum(a['fast'] or b['fast'] for a,b in zip(keep,full)),
        possibleAll=sum(a['fast'] or b['fast'] or c['fast'] for a,b,c in zip(keep,full,actual)))


def counts(rows):
    info={}
    for mode in rows[0]['runs']:
        g=[r['runs'][mode] for r in rows]
        info[mode]=dict(outcomes=Counter(map(type_of,g)),missed=sum(map(missed,g)),
            states=Counter(v['state'] for v in g),stops=Counter(v['reason'] for v in g if v['state']=='veto'),
            usage={stage:np.array([v.get('usage',{}).get(stage,[0]*4) for v in g],dtype=int).sum(0).tolist()
                   for stage in ('load','flight','recover','approach','brake')})
    return info


def prior(rows):
    before={z['name']:z for z in read('before')}
    problems=[]
    for row in rows:
        key=row['scene']['name']
        if key not in before:continue
        q=before[key]
        g=row['runs'];b=g['lever'];a=g['pivot']
        bar=b['contacts'][0][0] if b['contacts'] else None
        local=resolved(dict(scene=row['scene'],runs=dict(vault=a)),bar) if bar is not None else None
        problems.append(dict(name=key,old=type_of(b),new=type_of(a),bar=bar,local=local,
            passed=a['fast'],contacts=a['contacts'],reason=a['reason'],missed=missed(a),
            groups=[k for k in ('missed','fall','stop','front','rear','calf') if q[k]]))
    assert len(problems)==53
    summary={}
    for k in ('missed','fall','stop','front','rear','calf'):
        sub=[r for r in problems if k in r['groups']]
        summary[k]=dict(n=len(sub),local=sum(bool(r['local']) for r in sub),whole=sum(r['passed'] for r in sub),
            outcomes=Counter(r['new'] for r in sub),remainingMiss=sum(r['missed'] for r in sub))
    return summary,problems


def history():
    out={}
    earlier=read('regression')['rows']
    old=previous.read('archive')['rows']+previous.read('regression')['rows']
    archive=read('archive')['rows']
    for label,g,h in [('lever',archive,archive)]+[(s,earlier[i:j],old[i:j]) for s,i,j in
            [('span',0,224),('prism',224,448),('vault',448,672),('keel',672,784),('early',784,1084)]]:
        assert all(a['scene']==b['scene'] for a,b in zip(g,h,strict=True))
        changes=[]
        for a,b in zip(g,h):
            p=a['runs']['pivot'];q=b['runs']['lever']
            if p['fast']!=q['fast']:
                changes.append(dict(name=a['scene']['name'],passed=p['fast'],now=type_of(p),was=type_of(q)))
        out[label]=dict(n=len(g),pivot=sum(a['runs']['pivot']['fast'] for a in g),lever=sum(b['runs']['lever']['fast'] for b in h),
                     wins=sum(c['passed'] for c in changes),losses=sum(not c['passed'] for c in changes),changes=changes)
    return out


def movement(rows):
    episodes=[]
    for row in rows:
        r=row['runs']['pivot']
        intervals={}
        for v in r['effects']:
            if v['stage']=='brake':continue
            intervals.setdefault(v['anchor'],[]).append(v)
        for key,g in intervals.items():
            u=np.array([p['u'] for p in g])
            episodes.append(dict(name=row['scene']['name'],tick=key,stage=g[0]['stage'],
                kind='first' if g[0]['stage']=='load' else 'next',adv=g[0]['adv'],count=len(g),
                active=sum(any(p['u']) for p in g),held=sum(not p['gate'] for p in g),
                variation=np.sum(abs(np.diff(u,axis=0)),axis=0).tolist(),maxU=np.max(abs(u),axis=0).tolist(),
                visible=sum(p['visible'] for p in g),fast=r['fast']))
    save('intervals',episodes)
    group={}
    for key in ('first','next'):
        g=[v for v in episodes if v['kind']==key]
        group[key]=dict(n=len(g),active=sum(v['active']>0 for v in g),hold=sum(not v['active'] for v in g),
            varying=sum(max(v['variation'])>1e-4 for v in g),nScenes=len(set(v['name'] for v in g)),
            wheelTrim=sum(max(v['maxU'][5:7])>.01 for v in g),steer=sum(v['maxU'][7]>.001 for v in g))
    return group


def attribution(rows):
    """Change in outcome under each paired intervention, with net risk transfers."""
    result={}
    for m in ARMS[1:]:
        pairs=[(r['runs'][m],r['runs']['pivot']) for r in rows]
        changes=[]
        for row,(x,y) in zip(rows,pairs,strict=True):
            old,new=type_of(x),type_of(y)
            if old!=new or x['fast']!=y['fast'] or missed(x)!=missed(y):
                changes.append(dict(name=row['scene']['name'],old=old,new=new,
                    priorFast=x['fast'],nowFast=y['fast'],priorMiss=missed(x),nowMiss=missed(y)))
        def delta(f):
            return dict(avoided=sum(f(a) and not f(b) for a,b in pairs),
                        introduced=sum(f(b) and not f(a) for a,b in pairs))
        result[m]=dict(missed=delta(missed),fall=delta(lambda r:r['state']=='fallen'),
            front=delta(lambda r:type_of(r)=='F_foot'),rear=delta(lambda r:type_of(r)=='R_foot'),
            calf=delta(lambda r:type_of(r)=='R_calf'),collision=delta(lambda r:bool(r['contacts'])),
            fast=delta(lambda r:r['fast']),changes=changes)
    return result


def usage(rows):
    """Gate statistics separate abstention, partial scaling, and a saturated gate."""
    totals={}
    for name in ('all','visible','load','flight','recover','approach'):
        e=[p for r in rows for p in r['runs']['pivot']['effects'] if p['stage']!='brake' and
           (name=='all' or p['stage']==name or (name=='visible' and p['visible']))]
        u=np.array([p['u'] for p in e]).reshape(-1,8)
        totals[name]=dict(n=len(e),hold=sum(p['gate']==0 for p in e),full=sum(p['gate']==1 for p in e),
            partial=sum(0<p['gate']<1 for p in e),nonzero=int(np.count_nonzero(np.any(u,axis=1))),
            difference=[int(np.count_nonzero(abs(u[:,i]-u[:,i+1])>1e-4)) for i in (1,3,5)],
            p95=np.percentile(abs(u),95,axis=0).tolist() if len(u) else [])
    return totals


def review():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    archive=read('archive')['rows']
    groups={label:counts(g) for label,g in [('all',rows),('archive',archive),('beat',[r for r in rows if beat(r)])]}
    probes=read('probe')
    probe={k:paired([r for r in probes if r['anchor']==k or k=='all']) for k in ('all','first','next')}
    issues,problems=prior(archive)
    brakes={}
    for split in ('brake','pair_stop','old_brake','old_pair_stop'):
        cases=read(split)['rows']
        brakes[split]={}
        for m in cases[0]['runs']:
            valid=[r for r in cases if stopped(r,m,split.endswith('pair_stop'))]
            brakes[split][m]=dict(n=len(cases),passed=len(valid),
                chosen=sum(r['runs'][m]['reason']=='forecast' for r in cases),
                chosenGood=sum(r['runs'][m]['reason']=='forecast' for r in valid),
                minGap=min((v['holds'][m]['minGap'] for v in valid),default=None),
                states=Counter(type_of(r['runs'][m]) for r in cases),
                fail=[r['scene']['name'] for r in cases if not stopped(r,m,split.endswith('pair_stop'))])
    joint=[r['runs'] for r in rows if all(v['fast'] for v in r['runs'].values())]
    energy={m:float(np.mean([v[m]['end']['joules'] for v in joint])) for m in ARMS} if joint else {}
    transitions=[]
    for row in rows:
        g=row['runs'];a=g['pivot']
        if all(v['fast'] for v in g.values()):continue
        transitions.append(dict(name=row['scene']['name'],state=type_of(a),reason=a['reason'],contacts=a['contacts'],
            missed=missed(a),results={k:type_of(v) for k,v in g.items()},passed=[k for k in ARMS if g[k]['fast']]))
    save('transitions',transitions)
    save('attribution',attribution(rows))
    save('review',dict(groups=groups,probe=probe,prior=issues,problems=problems,history=history(),brakes=brakes,
        movement=movement(rows),gates=usage(rows),common=dict(n=len(joint),energy=energy)))
    check()


if __name__=='__main__':review()
