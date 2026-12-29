"""Descriptive attribution. Called after review, without updating any actor."""
from collections import Counter
import numpy as np
from .lever_eval import read,save,check,actor,previous
from .lever_fit import array
from .lever_review import type_of
from .lever_value import unpack,choose


def stops(rows):
    # Only identify a lost opportunity if the same controller without its
    # forecast veto actually completes the whole route, including speed gates.
    results=[]
    for row in rows:
        r=row['runs']['lever']
        s=row['runs']['no_stop']
        if not r['brake']:
            assert r['fast']==s['fast']
            continue
        results.append(dict(name=row['scene']['name'],cause=r['reason'],state=type_of(r),
                            alternative=type_of(s),lost=s['fast']))
    return results


def revisit():
    before=previous.read('diagnostics')['groups']['all']['warnings']
    now={(w['name'],w['rail']):w for w in read('warnings_archive') if w['part']=='calf'}
    archive={r['scene']['name']:r['runs']['lever'] for r in read('archive')['rows']}
    cases=[]
    for w in before:
        if w['actual']>=.02 or w['air']<.02:continue
        key=w['name'],w['rail']
        r=archive[key[0]]
        p=now.get(key)
        status=('censored' if p is None else 'clear' if p['actual']>=.02 else
                'warned' if p['lower']<.02 else 'miss')
        cases.append(dict(name=key[0],rail=key[1],prior=w,now=p,status=status,
                          passed=r['fast'],state=type_of(r)))
    assert len(cases)==6
    return cases


def ranking():
    # Supplementary ordinal check. One vote per state. Count exact ties
    # in predicted direction as half a point and exclude true ties.
    x,y=array('probe')
    predictions={}
    for k in ('lever','direct','template'):
        net=actor(k)
        dec=unpack(net)
        predictions[k]=np.asarray([choose(dec,net,z,'load',k)['pred'] for z in x])
    res={}
    for key,j,tolerance in [('rear',1,.003),('calf',2,.003),('settle',3,.01),
                             ('launch',4,.5),('finish',5,.5),('energy',7,2.),
                             ('time',13,.019),('nextRear',15,.003)]:
        i,k=np.triu_indices(7,1)
        truth=y[:,i,j]-y[:,k,j]
        mask=abs(truth)>tolerance
        n=mask.sum(1)
        if not n.any():continue
        group=dict(n=int((n>0).sum()),pairs=int(mask.sum()),cut=tolerance,accuracy={})
        for mode,z in predictions.items():
            direction=np.sign(z[:,i,j]-z[:,k,j])*np.sign(truth)
            fraction=np.where(mask,.5+.5*direction,0.).sum(1)/np.maximum(n,1)
            group['accuracy'][mode]=float(fraction[n>0].mean())
        res[key]=group
    return res


def audit():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    base=read('review')['problems']
    transitions={}
    for key in ('rear','stop','missedWarning'):
        group=[a for a in base if a[key]]
        transitions[key]=dict(n=len(group),passed=sum(a['passed'] for a in group),
            local=sum(bool(a['local']) for a in group),end=Counter(type_of(a) for a in group),
            previousNoStop=Counter(a['previousNoStop'] for a in group))
    common=[]
    for row in rows:
        g=row['runs']
        if all(a['fast'] for a in g.values()):common.append({k:a['end']['joules'] for k,a in g.items()})
    energy={k:float(np.mean([v[k] for v in common])) for k in common[0]} if common else {}
    by_arm={}
    for k in ('span','rule','direct','constant','no_stop','template'):
        both=Counter()
        for row in rows:
            g=row['runs']
            if g[k]['fast']!=g['lever']['fast']:
                missed=g[k] if g['lever']['fast'] else g['lever']
                both[('won_' if g['lever']['fast'] else 'lost_')+type_of(missed)]+=1
        by_arm[k]=both
    save('diagnostics',dict(stops=stops(rows),legacy=transitions,calf=revisit(),ranking=ranking(),
                            common=dict(n=len(common),energy=energy),shifts=by_arm))


if __name__=='__main__':audit()
