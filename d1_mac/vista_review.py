"""Paired incident ledger and command/physical takeoff attribution, after seal."""
from collections import Counter
from .vista_data import read,save
from .vista_eval import check,SETS
from .span_review import missed,type_of
from .cedar_review import authority
from .span_stop import stopped


def incident(r):
    if r['fast']:return 'pass'
    if missed(r):return 'unlaunched_'+type_of(r)
    if r['state']=='veto':return 'veto_'+str(r['reason'])
    return type_of(r)


def summarize(rows):
    return {m:dict(outcomes=Counter(incident(g['runs'][m]) for g in rows),
                   missed=sum(missed(g['runs'][m]) for g in rows),
                   forecast=sum(g['runs'][m]['reason']=='forecast' for g in rows))
            for m in rows[0]['runs']}


def review():
    check()
    data={k:read(k)['rows'] for k in SETS}
    rows=data['test']+data['stress']
    archive=data['archive']
    old=[]
    for g in archive:
        a,b=g['runs']['cedar'],g['runs']['vista']
        if a['reason']=='forecast' or missed(a):
            old.append(dict(name=g['scene']['name'],before=incident(a),after=incident(b),reason=b['reason'],
                            contact=b['contacts'],ok=b['fast']))
    assert len(old)==29
    delta={}
    for name in ('test','stress','archive','regression'):
        g=data[name]
        if name=='regression':
            from .cedar_eval import read as past
            before=[r['runs']['cedar'] for k in ('archive','regression') for r in past(k)['rows']]
        else:before=[r['runs']['cedar'] for r in g]
        b=Counter();records=[]
        for r,a in zip(g,before,strict=True):
            v=r['runs']['vista']
            if a['fast']!=v['fast'] or incident(a)!=incident(v):
                b[(incident(a)+' -> '+incident(v))]+=1
                records.append([r['scene']['name'],incident(a),incident(v)])
        delta[name]=dict(transitions=b,cases=records)
    launches=[]
    for row in rows:
        a,b=(row['runs'][m] for m in ('vista','no_timing'))
        first=[round((p['t']-q['t'])/.02) for p,q in zip(a['actions'],b['actions'])]
        audit=row['audit']
        launches.append(dict(name=row['scene']['name'],lead=first,now=sum(q[1]=='jump' and q[2]>0 for q in a['choices']),
            wait=sum(q[1]=='jump' and q[2]<=0 for q in a['choices']),
            physical=[audit[m]['flight'] for m in ('vista','no_timing')]))
    stops={}
    for k in ('brake','pair_stop','old_brake','old_pair_stop'):
        g=data[k]
        stops[k]={m:dict(n=len(g),strict=sum(stopped(r,m,k.endswith('pair_stop')) for r in g),
            choice=Counter(str(r['runs'][m]['reason']) for r in g),hold=Counter(r['holds'][m]['state'] for r in g))
            for m in g[0]['runs']}
    save('review',dict(old=old,delta=delta,summary=summarize(rows),archive=summarize(archive),
        commands=authority(rows,'vista'),stops=stops,timing=launches))
    print('old',Counter((r['before'],r['after']) for r in old))
    print('new',summarize(rows)['vista'])


if __name__=='__main__':review()
