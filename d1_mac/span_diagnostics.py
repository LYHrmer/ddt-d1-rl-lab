"""Post-lock descriptive checks. No training, selection or controller dependencies on these results."""
import numpy as np
from collections import Counter
from .span_review import type_of,missed
from .span_eval import actor,beat,check,read,save
from .span_value import estimate,unpack
from .span_fit import array


def forecasts():
    net=actor('span')
    model=unpack(net)
    x,y=array('probe')
    _,train=array('train')
    # Stronger than persistence: a training-set template per anchor and action.
    # For unsampled times fall back to the overall training mean, then zero.
    train_stages=np.array([v['anchor'] for v in read('train') if 'runs' in v])
    stages=[v['anchor'] for v in read('probe') if 'runs' in v]
    # 'next' has no distinct one-hot indicator. Combine both approach strata
    # so even a baseline template can be indexed from the input alone.
    stages=[s if s!='next' else 'approach' for s in stages]
    train_stages[train_stages=='next']='approach'
    def change(z):
        paths=z[:,:,11:].reshape(len(z),7,24,24)
        return paths[:,1:6]-paths[:,:1]
    def mean(z,fallback):
        n=np.isfinite(z).sum(axis=0)
        return np.where(n,np.nansum(z,axis=0)/np.maximum(n,1),fallback)
    dz=change(train)
    base=mean(dz,0.)
    lookup={s:mean(dz[train_stages==s],base) for s in set(stages)}
    target=change(y)
    p=np.array([estimate(model,r)[1] for r in x])
    pred=p[:,1:6]-p[:,:1]
    template=np.stack([lookup[s] for s in stages])
    result={}
    for name,section in [('near',slice(4)),('middle',slice(4,12)),('far',slice(12,None))]:
        result[name]={}
        for group,cols in [('pitch',[1]),('speed',[6]),('frontKnees',[10,14]),('rearKnees',[18,22]),
                           ('wheels',[11,15,19,23])]:
            errors={}
            for key,err in [('none',target),('template',target-template),('network',target-pred)]:
                gap=abs(err[:,:,section,:][...,cols])
                errors[key]=float(np.nanmean(gap))
            errors['contexts']=int(np.any(np.isfinite(gap),axis=(1,2,3)).sum())
            result[name][group]=errors
    return result


def detail(rows):
    warnings=[]
    transitions=[]
    phases={'air':[],'land':[]}
    replans=0
    overlap=0
    events=0
    for row in rows:
        s=row['runs']['span']
        b=row['runs']['prism']
        name=row['scene']['name']
        if not (s['fast'] and b['fast']):
            transitions.append(dict(name=name,before=type_of(b),after=type_of(s),missedBefore=missed(b),
                missedAfter=missed(s),contactsBefore=b['contacts'],contactsAfter=s['contacts'],
                oldFast=b['fast'],newFast=s['fast'],reason=s['reason']))
        events+=len(s['actions'])
        for key in phases:
            choices=[p for p in s['plans'] if p['stage']==key]
            for j,p in enumerate(choices):
                event=s['actions'][j]
                elapsed=p['tick']-1-round(event['t']*50)
                assert elapsed>0 and (j+1==len(s['actions']) or
                    (p['tick']-1)*.02<s['actions'][j+1]['t'])
                phases[key].append(elapsed)
                if key!='air':continue
                hit=any(i==j and part in ('RL_calf','RR_calf') for i,part in s['contacts'])
                if not (hit or s['state']=='finish' or j+1<len(s['actions'])):continue
                true=0. if hit else min(.20,max(0.,s['bodyMin'][j][3]))
                old=event['decision']
                quick=old['pred'][old['index']]
                value=p['pred'][p['index']]
                warnings.append(dict(name=name,rail=j,actual=true,hit=hit,tick=p['tick'],action=p['index'],
                    early=quick[15],air=value[8]-actor('span')['reserve'],risk=value[5]))
        for a in s['actions']:
            start=round(a['t']*50)+1
            end=start+a.get('duration',0)
            plans=[p for p in s['plans'] if start<p['tick']<end]
            air=next((p for p in plans if p['stage']=='air'),None)
            land=next((p for p in plans if p['stage']=='land'),None)
            if air and land:
                overlap+=1
                replans+=int(air['index']!=land['index'])
    def matrix(key):
        def flag(w):return w[key]<.020 if key!='risk' else w[key]>=.15
        return dict(low=sum(w['actual']<.020 for w in warnings),
                    miss=sum(w['actual']<.020 and not flag(w) for w in warnings),
                    falseAlarm=sum(w['actual']>=.020 and flag(w) for w in warnings),
                    missedContacts=sum(w['hit'] and not flag(w) for w in warnings))
    timing={k:dict(n=len(t),ms=(np.percentile(t,[0,50,100])*20).tolist()) for k,t in phases.items()}
    return dict(events=events,timing=timing,overlap=overlap,replans=replans,
        confusion={k:matrix(k) for k in ('early','air','risk')},warnings=warnings,transitions=transitions)


def main():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    data={s:detail(z) for s,z in [('archive',read('archive')['rows']),('all',rows),
                                  ('beat',[r for r in rows if beat(r)])]}
    for k,g in data.items():
        expected=read('review')['groups'][k]['calf']
        assert len(g['warnings'])==expected['n']
        assert g['confusion']['air']['miss']==expected['lower']['fn']
    save('diagnostics',dict(groups=data,change=forecasts()))


if __name__=='__main__':main()
