"""Preplanned descriptive checks. Never route score information to the driver."""
from collections import Counter
import numpy as np
from .span_eval import check,read,save,actor,beat,previous
from .span_value import unpack,estimate,policy
from .span_fit import array
from .span_stop import stopped,first_ok
from .vault_review import resolved


def probe():
    net=actor('span')
    m=unpack(net)
    x,y=array('probe')
    records=[r for r in read('probe') if 'runs' in r]
    paths=[]
    detail=[]
    for row,z,target in zip(records,x,y,strict=True):
        pred=policy(net,m,z,'span')
        values,p=estimate(m,z)
        a=pred['index']
        path=target[a,11:].reshape(24,24)
        current=z[27:51]
        ref=target[:,11:].reshape(7,24,24)
        paths.append((abs(p[a]-path),abs(current-path),abs(ref[1:6]-ref[:1]),
                      abs((p[1:6]-p[:1])-(ref[1:6]-ref[:1]))))
        detail.append(dict(name=row['name'],stage=row['anchor'],index=a,observed=int(np.isfinite(path[:,0]).sum()),
                           fast=row['runs'][a]['fast'],base=row['runs'][0]['fast'],
                           state=row['runs'][a]['state'],best=any(g['fast'] for g in row['runs']),
                           action=pred['pred'][a]))
    save('forecast',detail)
    def summarize(arr):
        z=np.array(arr).reshape(-1,24,24)
        group={}
        for k,start,end in [('near',0,4),('middle',4,12),('far',12,24)]:
            a=z[:,start:end,:]
            group[k]=dict(n=int(np.isfinite(a[:,:,0]).sum()),mae=np.nanmean(a,axis=(0,1)).tolist())
        return group
    stats={k:summarize(v) for k,v in zip(('actual','persistence','zeroChange','forecastChange'),zip(*paths))}
    selections={}
    for k in ('all','air','land','approach','next'):
        g=[r for r in detail if k=='all' or r['stage']==k]
        selections[k]=dict(n=len(g),fast=sum(r['fast'] for r in g),base=sum(r['base'] for r in g),
                          best=sum(r['best'] for r in g),states=Counter(r['state'] for r in g))
    return dict(selection=selections,metrics=stats)


def type_of(r):
    if not r['contacts']:return r['state']
    name=r['contacts'][0][1]
    return name[0]+name[2:] if name[:2] in ('FL','FR','RL','RR') else name


def missed(r):
    return bool(r['contacts'] and r['contacts'][0][0]>=len(r['actions']))


def detection(rows):
    events=[]
    margin=actor('span')['reserve']
    for row in rows:
        r=row['runs']['span']
        for j,z in enumerate([p for p in r['plans'] if p['stage']=='air']):
            hit=any(i==j and part in ('RL_calf','RR_calf') for i,part in r['contacts'])
            full=r['state']=='finish' or j+1<len(r['actions'])
            if not (hit or full):continue
            actual=0. if hit else min(.2,max(0.,r['bodyMin'][j][3]))
            pred=z['pred'][z['index']]
            events.append((actual,pred[8]-margin,pred[5]))
    y,low,prob=np.array(events).T
    def confusion(flag):
        return dict(tp=int(sum((y<.02)&flag)),fp=int(sum((y>=.02)&flag)),
                    fn=int(sum((y<.02)&~flag)),tn=int(sum((y>=.02)&~flag)))
    return dict(n=len(y),under20mm=int(sum(y<.02)),lower=confusion(low<.02),prob=confusion(prob>=.15),
                mae=float(np.mean(abs(y-low-margin))))


def review():
    check()
    tests=read('test')['rows']+read('stress')['rows']
    history=read('archive')['rows']
    groups={}
    for label,rows in [('all',tests),('beat',[r for r in tests if beat(r)]),('archive',history)]:
        arms={}
        for m in rows[0]['runs']:
            g=[r['runs'][m] for r in rows]
            arms[m]=dict(outcomes=Counter(type_of(r) for r in g),missed=sum(map(missed,g)),
                         reasons=Counter(r['reason'] or 'no-veto' for r in g if missed(r)),
                         usage={s:Counter(p['index'] for r in g for p in r['plans'] if p['stage']==s)
                                for s in ('air','land','approach')})
        groups[label]=dict(arms=arms,calf=detection(rows))
    problems=[]
    for r in history:
        old=r['runs']['prism']
        cause='missed' if missed(old) else 'calf' if type_of(old)=='R_calf' else 'fallen' if old['state']=='fallen' else None
        if not cause:continue
        now=r['runs']['span']
        j=old['contacts'][0][0] if old['contacts'] else None
        problems.append(dict(name=r['scene']['name'],cause=cause,index=j,old=old['contacts'],
           new=now['contacts'],state=now['state'],passed=now['fast'],missed=missed(now),reason=now['reason'],
           local=resolved(dict(scene=r['scene'],runs=dict(vault=now)),j) if j is not None else None))
    assert Counter(r['cause'] for r in problems)==dict(missed=15,calf=3,fallen=5)
    reg=read('regression')['rows']
    earlier=previous.read('regression')['rows']
    archive={}
    for k,g,prior in [('prism',history,history),('vault',reg[:224],previous.read('archive')['rows']),
                      ('keel',reg[224:336],earlier[:112]),('early',reg[336:],earlier[112:])]:
        changed=[]
        for r,p in zip(g,prior,strict=True):
            assert r['scene']==p['scene']
            a=r['runs']['span'];b=p['runs']['prism']
            if a['fast']!=b['fast']:
                changed.append(dict(name=r['scene']['name'],new=a['fast'],now=type_of(a),was=type_of(b)))
        archive[k]=dict(n=len(g),span=sum(r['runs']['span']['fast'] for r in g),
                        prism=sum(r['runs']['prism']['fast'] for r in prior),changed=changed,
                        wins=sum(r['new'] for r in changed),losses=sum(not r['new'] for r in changed))
    brakes={}
    for split in ('brake','old_brake','pair_stop'):
        g=read(split)['rows']
        brakes[split]={}
        for m in g[0]['runs']:
            good=[r for r in g if stopped(r,m,split=='pair_stop')]
            brakes[split][m]=dict(n=len(g),strict=len(good),
                minMargin=min((r['holds'][m]['minGap'] for r in good),default=None),
                policyStops=sum(r['runs'][m]['reason']=='forecast' for r in g),
                policySafe=sum(r['runs'][m]['reason']=='forecast' for r in good),
                states=Counter(type_of(r['runs'][m]) for r in g))
    save('review',dict(groups=groups,problems=problems,archive=archive,brakes=brakes,probe=probe()))


if __name__=='__main__':review()
