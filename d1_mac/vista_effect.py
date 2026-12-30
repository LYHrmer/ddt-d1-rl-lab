"""Exploratory after-seal diagnostics. Neither thresholds nor selection depend on this file."""
from collections import Counter
import numpy as np
from .vista_eval import check,read,save
from .vista_review import incident


def descriptive(runs):
    options=[q for r in runs for q in r['choices'] if q[1]=='jump']
    hz=[f[3] for r in runs for f in r['rhythm']]
    count=Counter(incident(r) for r in runs)
    return dict(n=len(runs),passed=sum(r['fast'] for r in runs),outcomes=count,
        jumps=sum(len(r['actions']) for r in runs),wait=sum(q[2]<=0 for q in options),
        now=sum(q[2]>0 for q in options),outside=sum(q[5]>.085 for q in options),
        outsideNow=sum(q[2]>0 and q[5]>.085 for q in options),cadence=len(hz),
        relativeRate=np.quantile(hz,[.05,.5,.95]).tolist(),
        active=sum(r['usage']['active'] for r in runs),ticks=sum(r['usage']['n'] for r in runs),
        requests=sum(r['usage']['limited'] for r in runs),
        soft=sum(r['usage']['slow'] for r in runs),
        missed=Counter(str(r['reason']) for r in runs if incident(r).startswith('unlaunched_')))


def changes(rows):
    values={}
    for key in ('warm','no_timing','no_cadence','no_motor','tied','no_memory','spatial','cedar'):
        both=[];first=[];different=0;air=[];swaps=[]
        for row in rows:
            a,b=row['runs']['vista'],row['runs'][key]
            if a['fast']!=b['fast']:swaps.append([row['scene']['name'],incident(a),incident(b)])
            different+=len(a['actions'])!=len(b['actions'])
            times=[round((u['t']-v['t'])*50) for u,v in zip(a['actions'],b['actions'])]
            both+=times
            if times:first.append(times[0])
            if key=='no_timing':
                m,n=(row['audit'][k]['flight'] for k in ('vista',key))
                if m and n and m[0] and n[0]:air.append(m[0][0]-n[0][0])
        def dist(v):return dict(n=len(v),earlier=sum(t<0 for t in v),same=v.count(0),later=sum(t>0 for t in v),
            medianAbsMs=float(np.median(np.abs(v))*20) if v else None)
        airStat=dist(air)
        if air:airStat['medianAbsMs']=float(np.median(np.abs(air))*2)
        values[key]=dict(firstTrigger=dist(first),pairedTriggers=dist(both),firstFlight=airStat,
            differentNumber=different,swaps=swaps)
    return values


if __name__=='__main__':
    check()
    rows=read('test')['rows']+read('stress')['rows']
    old=read('archive')['rows']
    summary=read('summary')['all']
    stop=read('review')['stops']
    ppo=read('ppo')
    q=read('continuous')
    deltas=[np.linalg.norm(np.array(y)-x).item() for x,y in zip(read('warm')['model'],q['free']['model'])]
    info=dict(training=dict(ticks=sum(t['stats']['ticks'] for t in ppo),rollouts=sum(len(t['trials']) for t in ppo),
        epoch=q['epoch'],weightChanges=deltas),historical=descriptive([r['runs']['vista'] for r in old]),
        independent=descriptive([r['runs']['vista'] for r in rows]),differences=changes(rows))
    save('effects',info)
    print('independent',info['independent'])
    for key in ('warm','no_timing','no_motor','no_cadence'):
        print(key,info['differences'][key]['firstTrigger'])
