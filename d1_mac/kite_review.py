"""Post-lock diagnostics only. Do not load these results into any policy."""
from collections import Counter
import numpy as np
from .kite_eval import read,save,check,ARMS
from .span_review import missed
from .span_stop import stopped

def outcomes(rows,arm):
    results=[r['runs'][arm] for r in rows]
    primary=Counter(r['contacts'][0][1] for r in results if r['contacts'])
    return dict(n=len(rows),ok=sum(r['fast'] for r in results),
        first=primary,states=Counter(r['state'] for r in results),
        failures=Counter(r['reason'] for r in results if not r['fast'] and r['reason']),
        noTrigger=sum(missed(r) for r in results),triggers=sum(len(r['actions']) for r in results))

def transfer(rows,left):
    recovered=[];lost=[];same=0
    for row in rows:
        a,b=row['runs'][left],row['runs']['kite']
        item=dict(name=row['scene']['name'],previous=a['state'],now=b['state'],
            reason=b['reason'],contacts=b['contacts'],before=a['contacts'])
        if a['fast'] and not b['fast']:lost.append(item)
        if not a['fast'] and b['fast']:recovered.append(item)
        same+=int(a['fast'] and b['fast'])
    return dict(recovered=recovered,lost=lost,common=same)

def flight(rows,arm):
    changes=[]
    for r in rows:
        for j,(u,v) in enumerate(zip(r['audit']['kite']['flight'],r['audit'][arm]['flight'])):
            if not u or not v:continue
            changes.append([r['scene']['name'],j,(u[0]-v[0])*2,(u[1]-v[1])*2])
            if j==0 and arm=='zero_lead':
                if r['runs']['kite']['actions'][0]['lead']==0:assert u==v
    return dict(paired=len(changes),changed=sum(x[2]!=0 for x in changes),
                first=sum(x[1]==0 and x[2]!=0 for x in changes),events=changes)

def main():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    old=read('archive')['rows']
    fronts=[r for r in old if missed(r['runs']['vista'])]
    aft=[r for r in old if r['runs']['vista']['contacts'] and
         r['runs']['vista']['contacts'][0][1] in ('RL_foot','RR_foot')]
    launches=[z for row in rows for z in row['runs']['kite']['actions']]
    durations=[z['duration'] for z in launches if 'duration' in z]
    starts=[z['lead'] for z in launches]
    decisions=[p for row in rows for p in row['runs']['kite']['proposals']]
    report=dict(sets={m:outcomes(rows,m) for m in ARMS},
        matched={k:transfer(rows,k) for k in ('rule','direct','vista','distilled','matched','sequence','no_timing')},
        archive=transfer(old,'vista'),oldNoTrigger=outcomes(fronts,'kite'),oldRear=outcomes(aft,'kite'),
        flight={k:flight(rows,k) for k in ('vista','no_timing','distilled','matched','sequence')},
        lead=dict(opportunities=len(decisions),starts=len(starts),nonzero=sum(x>0. for x in starts),
            beyond=sum(x>.085 for x in starts),maxM=max(starts),completed=len(durations),
            durationTicks=np.percentile(durations,[0,25,50,75,100]).tolist()),
        stops={})
    for key in ('brake','pair_stop'):
        cases=read(key)['rows']
        report['stops'][key]={}
        for mode in ARMS:
            good=[r for r in cases if stopped(r,mode,key=='pair_stop')]
            report['stops'][key][mode]=dict(n=len(good),
                causes=Counter(r['runs'][mode]['reason'] for r in good),
                margin=min((r['holds'][mode]['minGap'] for r in good),default=None))
    report['flight']['zero_lead']=flight(read('timing')['rows'],'zero_lead')
    meters=[r['audit']['kite']['servo'] for r in rows]
    report['servo']=dict(active=sum(m['active'] for m in meters),material=sum(m['materialTicks'] for m in meters),
        counts=np.sum([m['counts'] for m in meters],axis=0).tolist())
    save('review',report)
    for k,v in report['sets'].items():print(k,v['ok'],v['states'],v['noTrigger'])
    print('lead',report['lead'])

if __name__=='__main__':main()
