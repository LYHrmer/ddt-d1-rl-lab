"""Post-lock forecast calibration and event-level collision accounting."""
from collections import Counter
import numpy as np
from .prism_eval import check,read,save,actor,beat,previous
from .prism_value import unpack,predict,rank
from .prism_fit import target

KEYS=('frontFoot','rearFoot','frontCalf','rearCalf')


def confusion(rows):
    rows=[r for r in rows if r['y'] is not None]
    if not rows:return dict(n=0)
    actual=np.array([r['y'] for r in rows])
    low=actual<.02
    result=dict(n=len(actual),low=int(low.sum()))
    for key in ('old','mean','lower','risk'):
        if key not in rows[0]:continue
        z=np.array([r[key] for r in rows])
        alarm=z>=.15 if key=='risk' else z<.02
        result[key]=dict(tp=int(sum(low&alarm)),fn=int(sum(low&~alarm)),fp=int(sum(~low&alarm)),
                         tn=int(sum(~low&~alarm)),mae=None if key=='risk' else float(np.mean(abs(actual-z))),
                         below=float(np.mean(actual<z)) if key!='risk' else None)
    return result


def detection(rows):
    samples={k+str(t):[] for k in KEYS for t in (0,8)}
    for row in rows:
        r=row['runs']['prism']
        for j,e in enumerate(r['actions']):
            if 'decision' not in e:continue
            i=e['decision']['index']
            for k,key in enumerate(KEYS):
                hit=any(bar==j and part.startswith('FR'[k%2]) and part.endswith(('_foot','_calf')[k//2])
                        for bar,part in r['contacts'])
                full=r['state']=='finish' or j+1<len(r['actions'])
                actual=0. if hit else min(.20,max(0.,r['bodyMin'][j][k])) if full else None
                for age,name in ((0,'early'),(8,'decision')):
                    # Always evaluate the action actually executed, even for
                    # the preview. Do not score early's unexecuted argmax.
                    p=e[name]['pred'][i]
                    samples[key+str(age)].append(dict(y=actual,mean=p[k],risk=p[6+k],lower=p[12+k]))
    return {k:confusion(data) for k,data in samples.items()}


def probe():
    net=actor('prism')
    ensemble=unpack(net)
    trails=[r for r in read('probe') if 'runs' in r]
    outcomes=Counter()
    delta=[]
    traces=[]
    for r in trails:
        y=np.array([target(v) for v in r['runs']])
        x=predict(ensemble,r['x'][1])
        i=int(rank(x,net['weights'],'prism')[:,11].argmax())
        delta.extend([(u[:6]-x[0,:6])-(v[:6]-y[0,:6]) for u,v in zip(x[1:],y[1:])])
        hits=[v['fast'] for v in r['runs']]
        outcomes.update(dict(bestPossible=any(hits),chosen=hits[i],vault=hits[0],
                             wins=hits[i] and not hits[0],losses=hits[0] and not hits[i]))
        traces.append(dict(name=r['name'],choice=i,actual=hits,table=rank(x,net['weights'],'prism').round(8).tolist()))
    save('counterfactual',traces)
    d=np.asarray(delta)
    return dict(n=len(trails),counts=outcomes,pairedN=np.isfinite(d).sum(axis=0).tolist(),
                deltaMAE=np.nanmean(abs(d),axis=0).tolist())


def contact(r):
    if not r['contacts']:return r['state']
    part=r['contacts'][0][1]
    return part[0]+part[2:] if part[:2] in ('FL','FR','RL','RR') else part


def review():
    check()
    old=read('legacy_detection')
    tests=read('test')['rows']+read('stress')['rows']
    prior=read('archive')['rows']
    groups={'new':tests,'beat':[r for r in tests if beat(r)],'old':prior}
    stats={}
    for g,rows in groups.items():
        events=[e for row in rows for e in row['runs']['prism']['actions'] if 'decision' in e]
        transfers=[]
        for row in rows:
            oldrun,newrun=(row['runs'][k] for k in ('vault','prism'))
            if oldrun['contacts'] and newrun['contacts']:
                i,j=(r['contacts'][0][0] for r in (oldrun,newrun))
                if i==j and contact(oldrun)!=contact(newrun):
                    transfers.append(dict(name=row['scene']['name'],index=i,before=contact(oldrun),after=contact(newrun)))
        stats[g]=dict(transfers=transfers,selection=Counter(e['decision']['index'] for e in events),
            changed=sum(e['early']['index']!=e['decision']['index'] for e in events),
            events=len(events),detection=detection(rows),
            first={k:Counter(contact(r['runs'][k]) for r in rows) for k in rows[0]['runs']},
            transitions=Counter(contact(r['runs']['vault'])+' > '+contact(r['runs']['prism']) for r in rows))
    reg=read('regression')['rows']
    archive={}
    for k,prior_rows in [('archive',prior),('keel',reg[:112]),('earlier',reg[112:])]:
        base=prior_rows if k=='archive' else previous.read('archive' if k=='keel' else 'regression')['rows']
        a=[]
        b=[]
        detail=[]
        for row,orig in zip(prior_rows,base,strict=True):
            assert row['scene']==orig['scene']
            r=row['runs']['prism']
            p=orig['runs']['vault']
            a.append(r['fast'])
            b.append(p['fast'])
            if r['fast']!=p['fast'] or p['contacts'] or r['contacts']:
                j=p['contacts'][0][0] if p['contacts'] else None
                ok=None
                if j is not None:
                    from .vault_review import resolved
                    ok=resolved(dict(scene=row['scene'],runs=dict(vault=r)),j)
                detail.append(dict(name=row['scene']['name'],was=p['fast'],now=r['fast'],before=p['contacts'],
                                   after=r['contacts'],state=r['state'],local=ok))
        archive[k]=dict(vault=sum(b),prism=sum(a),n=len(a),wins=sum(i and not j for i,j in zip(a,b)),
                        losses=sum(j and not i for i,j in zip(a,b)),events=detail)
    brakes={}
    for split in ('brake','old_brake'):
        rows=read(split)['rows']
        brakes[split]=dict(n=len(rows),held=sum(r['hold']['held'] for r in rows),
                           minGap=min((r['hold']['minGap'] for r in rows if r['hold']['held']),default=None))
    save('review',dict(groups=stats,archive=archive,brakes=brakes,probe=probe(),
             historical={str(t):confusion([r for r in old if r['age']==t]) for t in (0,8)}))


if __name__=='__main__':review()
