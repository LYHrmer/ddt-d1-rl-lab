"""Predeclared checks, downstream of the sealed driving and stop trials."""
from collections import Counter
import numpy as np
from .lever_eval import check,read,save,actor,beat,previous,ARMS
from .lever_fit import array
from .lever_value import unpack,choose
from .lever_rules import pick
from .span_review import missed,type_of
from .span_stop import stopped
from .vault_review import resolved

MEASURES={'front':0,'rear':1,'calf':2,'settle':3,'launch':4,'finish':5,'danger':6,'energy':7,
          'rearLow':8,'calfLow':9,'time':13,'speed':14,'nextRear':15,'missed':16}


def compare(y,predictions):
    # One observation per context, so six contrasts do not count as six
    # independent scenes. Non-contact censored returns stay unlabelled.
    result={}
    delta=y[:,1:]-y[:,:1]
    for name,j in MEASURES.items():
        truth=delta[:,:,j]
        n=np.isfinite(truth).sum(axis=1)
        valid=n>0
        if not valid.any():continue
        stats={}
        for k,z in predictions.items():
            if k=='zero':d=np.zeros_like(truth)
            else:d=z[:,1:,j]-z[:,:1,j]
            err=np.nansum(abs(truth-d),axis=1)[valid]/n[valid]
            stats[k]=err
        base=stats['lever']
        sample=np.random.default_rng(55217).integers(len(base),size=(10000,len(base)))
        result[name]=dict(n=len(base),pairs=int(n.sum()),mae={k:float(z.mean()) for k,z in stats.items()},
            ci={k:np.percentile((base-z)[sample].mean(axis=1),[2.5,97.5]).tolist() for k,z in stats.items()})
    return result


def probe():
    x,y=array('probe')
    rows=[z for z in read('probe') if 'runs' in z]
    predictions={'zero':None}
    choices={}
    for arm in ('lever','direct','template'):
        net=actor(arm)
        models=unpack(net)
        plans=[choose(models,net,a,'load',arm) for a in x]
        predictions[arm]=np.array([v['pred'] for v in plans])
        choices[arm]=[v['index'] for v in plans]
    choices['rule']=[pick(actor('rule'),a,'load','rule') for a in x]
    choices['base']=[0]*len(x)
    selection={}
    for k,indices in choices.items():
        a=[row['runs'][i] for i,row in zip(indices,rows,strict=True)]
        selection[k]=dict(fast=sum(r['fast'] for r in a),states=Counter(r['state'] for r in a),
            launches=sum(len(r['actions'])>=2 for r in a),usage=Counter(indices))
    chosen=[]
    for i,row in enumerate(rows):
        options=row['runs']
        a=choices['lever'][i]
        chosen.append(dict(name=row['name'],index=a,fast=options[a]['fast'],base=options[0]['fast'],
            best=any(v['fast'] for v in options),tick=row['tick'],pred=predictions['lever'][i].tolist()))
    save('choices',chosen)
    return dict(n=len(rows),best=sum(r['best'] for r in chosen),selection=selection,
                contrasts=compare(y,predictions))


def warnings(rows):
    info=[]
    for row in rows:
        r=row['runs']['lever']
        for j,e in enumerate(p for p in r['effects'] if p['stage']=='load'):
            event=r['actions'][j]
            assert abs(event['t']+.16-(e['tick']-1)*.02)<1.e-7
            early=event['decision']
            q=early['pred'][early['index']]
            pred=e['pred'][e['index']]
            for tag,col,mean,low,risk in [('foot',1,1,11,8),('calf',3,2,12,9)]:
                hit=any(k==j and part.startswith('R') and part.endswith(tag) for k,part in r['contacts'])
                if not (hit or r['state']=='finish' or j+1<len(r['actions'])):continue
                actual=0. if hit else float(np.clip(r['bodyMin'][j][col],0.,.2))
                info.append(dict(name=row['scene']['name'],rail=j,part=tag,hit=hit,actual=actual,
                      lower=pred[low],mean=pred[mean],risk=pred[risk],prior=q[12+col],action=e['index']))
    return info


def confusion(info):
    summary={}
    for tag in ('foot','calf'):
        rows=[w for w in info if w['part']==tag]
        def stats(k):
            def warn(w):return w[k]>=.15 if k=='risk' else w[k]<.020
            return dict(tp=sum(w['actual']<.020 and warn(w) for w in rows),
                        fn=sum(w['actual']<.020 and not warn(w) for w in rows),
                        fp=sum(w['actual']>=.020 and warn(w) for w in rows),
                        contactMiss=sum(w['hit'] and not warn(w) for w in rows))
        summary[tag]=dict(n=len(rows),low=sum(w['actual']<.02 for w in rows),
                          hits=sum(w['hit'] for w in rows),
                          **{k:stats(k) for k in ('lower','risk','prior','mean')})
    return summary


def legacy(rows):
    old={r['name']:r for r in read('before')}
    assert len(old)==46 and sum(r['rear'] for r in old.values())==25
    problems=[]
    for row in rows:
        name=row['scene']['name']
        if name not in old:continue
        q=old[name]
        s=row['runs']['span']
        r=row['runs']['lever']
        j=s['contacts'][0][0] if s['contacts'] else None
        local=resolved(dict(scene=row['scene'],runs=dict(vault=r)),j) if j is not None else None
        problems.append(dict(name=name,rear=q['rear'],missedWarning=q['missedWarning'],stop=q['stop'],
                             past=s['contacts'],bar=j,local=local,passed=r['fast'],state=r['state'],
                             contacts=r['contacts'],reason=r['reason'],previousNoStop=q['noStop']))
    assert len(problems)==46
    return problems


def review():
    check()
    test=read('test')['rows']+read('stress')['rows']
    history=read('archive')['rows']
    earlier=read('regression')['rows']
    report={}
    for label,rows in [('all',test),('beat',[r for r in test if beat(r)]),('archive',history)]:
        arms={}
        for mode in rows[0]['runs']:
            g=[z['runs'][mode] for z in rows]
            arms[mode]=dict(outcomes=Counter(type_of(r) for r in g),missed=sum(missed(r) for r in g),
                stops=Counter(r['reason'] for r in g if r['state']=='veto'),
                choices={stage:Counter(v['index'] for r in g for v in r.get('effects',[]) if v['stage']==stage)
                         for stage in ('load','brake')})
        w=warnings(rows)
        if label!='beat':save('warnings_'+label,w)
        report[label]=dict(arms=arms,warnings=confusion(w))
    transitions=[]
    for row in test:
        v=row['runs']
        r=v['lever']
        if r['fast'] and all(v[k]['fast'] for k in ('span','rule','no_stop','direct')):continue
        transitions.append(dict(name=row['scene']['name'],state=type_of(r),reason=r['reason'],
            contacts=r['contacts'],passed=r['fast'],results={k:type_of(a) for k,a in v.items()},
            success=[m for m in ARMS if v[m]['fast']]))
    save('transitions',transitions)
    historyStats={}
    baseline=previous.read('archive')['rows']+previous.read('regression')['rows']
    for k,ours,prior in [('span',history,history),('prism',earlier[:224],baseline[:224]),
              ('vault',earlier[224:448],baseline[224:448]),('keel',earlier[448:560],baseline[448:560]),
              ('early',earlier[560:],baseline[560:])]:
        assert all(a['scene']==b['scene'] for a,b in zip(ours,prior,strict=True))
        changes=[dict(name=a['scene']['name'],passed=a['runs']['lever']['fast'],now=type_of(a['runs']['lever']),
                      was=type_of(b['runs']['span'])) for a,b in zip(ours,prior,strict=True)
                 if a['runs']['lever']['fast']!=b['runs']['span']['fast']]
        historyStats[k]=dict(n=len(ours),lever=sum(a['runs']['lever']['fast'] for a in ours),
                span=sum(b['runs']['span']['fast'] for b in prior),changes=changes,
                wins=sum(g['passed'] for g in changes),losses=sum(not g['passed'] for g in changes))
    brakes={}
    for split in ('brake','pair_stop','old_brake','old_pair_stop'):
        rows=read(split)['rows']
        brakes[split]={}
        for mode in rows[0]['runs']:
            good=[r for r in rows if stopped(r,mode,split.endswith('pair_stop'))]
            brakes[split][mode]=dict(n=len(rows),strict=len(good),
                minGap=min((r['holds'][mode]['minGap'] for r in good),default=None),
                chosen=sum(r['runs'][mode]['reason']=='forecast' for r in rows),
                chosenGood=sum(r['runs'][mode]['reason']=='forecast' for r in good),
                states=Counter(type_of(r['runs'][mode]) for r in rows))
    save('review',dict(groups=report,problems=legacy(history),history=historyStats,brakes=brakes,probe=probe()))
    check()


if __name__=='__main__':review()
