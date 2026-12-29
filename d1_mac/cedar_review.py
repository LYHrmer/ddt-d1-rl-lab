"""After lock only. Paired outcomes, torque delivery and timing diagnostics."""
from collections import Counter
import numpy as np
from .cedar_eval import check,read,save,previous,ARMS,beat
from .span_review import type_of,missed
from .span_stop import stopped
from .vault_review import resolved


def counts(rows):
    info={}
    for mode in rows[0]['runs']:
        g=[r['runs'][mode] for r in rows]
        info[mode]=dict(outcomes=Counter(map(type_of,g)),missed=sum(map(missed,g)),
            states=Counter(v['state'] for v in g),stops=Counter(v['reason'] for v in g if v['state']=='veto'))
        if mode in ('pivot','lever','direct','constant','span','old_rule'):continue
        u=[v['usage'] for v in g]
        totals={k:sum(v[k] for v in u) for k in ('n','flips','active','visibleActive','limited','slow','leads')}
        stages={stage:np.sum([v['stages'].get(stage,[0]*4) for v in u],axis=0).tolist()
                for stage in ('cruise','load','push','tuck','extend','recover','brake')}
        info[mode]['usage']=dict(totals,stages=stages,split=np.sum([v['split'] for v in u],axis=0).tolist(),
            slowRoutes=sum(v['slow']>0 for v in u),flipRoutes=sum(v['flips']>0 for v in u))
    return info


def authority(rows,mode):
    g=[r['audit'][mode] for r in rows]
    data=np.sum([z['stats'] for z in g],axis=0)
    cols=('requested','suppressed','targets','outside','baseOutside','delayed','first','any','saturated','onePct','fivePct')
    def report(arr):return dict(zip(cols,map(int,arr),strict=True))
    byJoint={}
    for j,part in enumerate(('hip','thigh','knee','wheel')):
        for k,side in ((0,'front'),(8,'rear')):
            byJoint[side+'_'+part]=report(data[:,[k+j,k+j+4]].sum(1))
    v={k:sum(z[k] for z in g) for k in ('n','active','flips','sameStage','sameVisible','slow')}
    v.update(flipInside=sum(z['sameStage']>0 for z in g),flipVisible=sum(z['sameVisible']>0 for z in g))
    return dict(v,total=report(data.sum(1)),byJoint=byJoint,peak=np.max([z['peak'] for z in g],axis=0).tolist(),
                meanError=(np.sum([z['err'] for z in g],axis=0)/(v['n']-len(g))).tolist())


def timing(rows):
    # A non-zero early cue is not evidence of a changed takeoff. Compare the
    # first departure, and then all paired departures. Later states may differ.
    out={}
    for key in ('no_timing','frozen_gate','short','no_memory','pivot','rule'):
        pairs=[];oneSided=[]
        for row in rows:
            g=row['runs'];a,b=(m['actions'] for m in (g['cedar'],g[key]))
            for j,(p,q) in enumerate(zip(a,b)):
                pairs.append([row['scene']['name'],j,round((p['t']-q['t'])/.02)])
            if len(a)!=len(b):oneSided.append([row['scene']['name'],len(a),len(b)])
        first=[v for _,j,v in pairs if j==0]
        out[key]=dict(first=len(first),earlier=sum(v<0 for v in first),later=sum(v>0 for v in first),
                      paired=len(pairs),shifted=sum(v!=0 for _,_,v in pairs),unmatched=oneSided,
                      changes=[p for p in pairs if p[2]])
    flights=[];missing=[]
    for row in rows:
        a,b=(row['audit'][k]['flight'] for k in ('cedar','no_timing'))
        for j in range(max(len(a),len(b))):
            x=a[j] if j<len(a) else None
            y=b[j] if j<len(b) else None
            if x and y:flights.append([row['scene']['name'],j,2*(x[0]-y[0])])
            else:missing.append([row['scene']['name'],j,x,y])
    first=[v for _,j,v in flights if j==0]
    out['liftOff']=dict(paired=len(flights),first=len(first),earlier=sum(v<0 for v in first),
        later=sum(v>0 for v in first),shifted=sum(v!=0 for _,_,v in flights),
        changesMs=[p for p in flights if p[2]],missing=missing)
    return out


def paired(probes):
    rows=[r for r in probes if 'runs' in r]
    out=dict(n=len(rows),missing=[r['name'] for r in probes if 'runs' not in r])
    for j,k in enumerate(('hold','open','actual')):
        trials=[r['runs'][j] for r in rows]
        windows=[r['windows'][j] for r in rows]
        out[k]=dict(fast=sum(v['fast'] for v in trials),outcomes=Counter(map(type_of,trials)),
            ticks=sum(map(len,windows)),active=sum(max(map(abs,v['u']))>1e-6 for w in windows for v in w),
            switched=sum(len({v['gate']>0 for v in w})>1 for w in windows))
        if j!=2:
            out[k]['wins']=[r['name'] for r in rows if r['runs'][2]['fast'] and not r['runs'][j]['fast']]
            out[k]['losses']=[r['name'] for r in rows if r['runs'][j]['fast'] and not r['runs'][2]['fast']]
    out['different']=[r['name'] for r in rows if len({z['fast'] for z in r['runs']})>1]
    out['anySuccess']=sum(any(z['fast'] for z in r['runs']) for r in rows)
    return out


def prior(rows):
    before={z['name']:z for z in read('before')}
    problems=[]
    for row in rows:
        key=row['scene']['name']
        if key not in before:continue
        q=before[key]
        g=row['runs'];b=g['pivot'];a=g['cedar']
        bar=b['contacts'][0][0] if b['contacts'] else None
        local=resolved(dict(scene=row['scene'],runs=dict(vault=a)),bar) if bar is not None else None
        problems.append(dict(name=key,old=type_of(b),new=type_of(a),bar=bar,local=local,
            passed=a['fast'],contacts=a['contacts'],reason=a['reason'],missed=missed(a),
            groups=[k for k in ('missed','fall','stop','front','rear','calf') if q[k]]))
    assert len(problems)==45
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
    for label,g,h in [('pivot',archive,archive)]+[(s,earlier[i:j],old[i:j]) for s,i,j in
            [('lever',0,224),('span',224,448),('prism',448,672),('vault',672,896),
             ('keel',896,1008),('early',1008,1308)]]:
        assert all(a['scene']==b['scene'] for a,b in zip(g,h,strict=True))
        changes=[]
        for a,b in zip(g,h):
            p=a['runs']['cedar'];q=b['runs']['pivot']
            if p['fast']!=q['fast']:
                changes.append(dict(name=a['scene']['name'],passed=p['fast'],now=type_of(p),was=type_of(q)))
        out[label]=dict(n=len(g),cedar=sum(a['runs']['cedar']['fast'] for a in g),pivot=sum(b['runs']['pivot']['fast'] for b in h),
                     wins=sum(c['passed'] for c in changes),losses=sum(not c['passed'] for c in changes),changes=changes)
    return out


def attribution(rows):
    """Change in outcome under each paired intervention, with net risk transfers."""
    result={}
    for m in ARMS[1:]:
        pairs=[(r['runs'][m],r['runs']['cedar']) for r in rows]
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


def review():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    archive=read('archive')['rows']
    groups={label:counts(g) for label,g in [('all',rows),('archive',archive),('beat',[r for r in rows if beat(r)])]}
    probes=read('probe')
    probe=paired(probes)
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
        g=row['runs'];a=g['cedar']
        if all(v['fast'] for v in g.values()):continue
        transitions.append(dict(name=row['scene']['name'],state=type_of(a),reason=a['reason'],contacts=a['contacts'],
            missed=missed(a),results={k:type_of(v) for k,v in g.items()},passed=[k for k in ARMS if g[k]['fast']]))
    save('transitions',transitions)
    save('attribution',attribution(rows))
    save('review',dict(groups=groups,probe=probe,prior=issues,problems=problems,history=history(),brakes=brakes,
        authority={k:authority(rows,k) for k in ('cedar','additive')},
        timing=timing(rows),common=dict(n=len(joint),energy=energy)))
    check()


if __name__=='__main__':review()
