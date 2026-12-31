"""Post-seal measurements. No diagnostic labels are imported by the driver."""
from collections import Counter
import numpy as np
from .forge_eval import check,read,save,ARMS,describe
from .span_review import missed
from .kite_review import outcomes
from .span_stop import stopped

from .axis_eval import compare

def reached(r):
    rail=r['rails'][0]
    return bool(rail.get('over') and not any(k==0 for k,name in r['contacts']) and
                rail['airAtCentre'] and rail['air']>100 and rail['gap']>0 and rail['speed']>=1.8)

def gaps(rows,ref):
    pairs=[(r['runs']['forge'],r['runs'][ref]) for r in rows]
    complete=[(a,b) for a,b in pairs if reached(a) and reached(b)]
    out=dict(primary=sum(reached(a) for a,b in pairs),reference=sum(reached(b) for a,b in pairs),
             common=len(complete))
    for j,n in enumerate(('front','rear','frontCalf','rearCalf')):
        if not complete:continue
        a,b=map(np.array,zip(*[(a['bodyMin'][0][j]*1000,b['bodyMin'][0][j]*1000) for a,b in complete]))
        m=compare(a,b)
        out[n]=dict(m,forge=m.pop('axis'),medianGain=float(np.median(a-b)),larger=sum(a>b),smaller=sum(a<b),
                    p10=np.percentile([a,b],10,axis=1).tolist())
    return out

def paired(rows,arm,result):
    ticks=[];gained=[];lost=[];changed=0
    for row in rows:
        name=row['scene']['name']
        a,b=[row['runs'][k] for k in ('forge',arm)]
        if a['fast']!=b['fast']:(gained if a['fast'] else lost).append(name)
        if a['end']!=b['end']:changed+=1
        i,j=[row['audit'][k]['flight'] for k in ('forge',arm)]
        if i and j and i[0] and j[0]:ticks.append((i[0][0]-j[0][0])*2)
    return dict(**outcomes(rows,arm),energy=result['common'].get('joules'),changed=changed,
        gain=gained,loss=lost,strictGaps=gaps(rows,arm),
        lift=dict(early=sum(t<0 for t in ticks),same=ticks.count(0),late=sum(t>0 for t in ticks),
            unpaired=len(rows)-len(ticks)))

def cases(rows):
    return [{k:row['scene'][k] for k in ('name','speed')}|dict(state=r['state'],contacts=r['contacts'],
        reason=r['reason'],miss=missed(r),durations=[event.get('duration') for event in r['actions']],
        authority=r['agency'],flight=row['audit']['forge']['flight'])
        for row in rows for r in [row['runs']['forge']] if not r['fast']]

def review():
    check()
    stress=read('stress')['rows']
    rows=read('test')['rows']+stress
    low=[r for r in stress if r['scene']['speed']<=1.94]
    high=[r for r in stress if r['scene']['speed']>=2.235]
    assert len(low)==len(high)==64
    stats={}
    for k,subset in (('all',rows),('low',low),('high',high)):
        comparisons=describe(subset)
        stats[k]={arm:paired(subset,arm,comparisons[arm]) for arm in ARMS}
    stats['failures']=cases(rows)
    meters=[r['audit']['forge']['servo'] for r in rows]
    stats['execution']=dict(active=sum(m['active'] for m in meters),material=sum(m['materialTicks'] for m in meters),
        counts=np.array([m['counts'] for m in meters]).sum(0).tolist())
    totals=Counter()
    launches=[]
    for row in rows:
        a=row['runs']['forge']
        totals.update(a['agency'])
        launches.extend(a['actions'])
    durations=[l['duration'] for l in launches if 'duration' in l]
    stats['authority']=dict(totals=totals,triggered=len(launches),durations=Counter(durations),
        exitPercentile=np.percentile(durations,[0,10,50,90,100]).tolist(),
        changes=np.percentile([l['extra']*1000 for l in launches],[0,10,50,90,100]).tolist())
    stats['archive']={}
    for key in ('archive','regression'):
        z=read(key)['rows']
        stats['archive'][key]={k:outcomes(z,k) for k in z[0]['runs']}
        if key=='archive':
            m=[r for r in z if missed(r['runs']['echo'])]
            stats['archive']['echoMissed']=dict(total=len(m),now=outcomes(m,'forge'))
    stats['stops']={}
    for key in ('brake','pair_stop'):
        z=read(key)['rows']
        stats['stops'][key]={k:dict(ok=sum(stopped(r,k,key=='pair_stop') for r in z),
            reasons=Counter(str(r['runs'][k]['reason']) for r in z),
            states=Counter(r['runs'][k]['state'] for r in z)) for k in ARMS}
    save('review',stats)
    print('review',stats['authority']['totals'],stats['execution']['material'],flush=True)

if __name__=='__main__':review()
