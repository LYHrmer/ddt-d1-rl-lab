"""Post-seal forensic replay of misses. No controller input or checkpoint changes."""
import json
import numpy as np
from .forge_eval import read,check,simulate,save
from .span_review import missed

def inspect(row):
    trail=[]
    def trace(s,a,first):
        if first:return
        x=a.raw
        # Log the controller's own estimate at the tick, not base velocity.
        event=dict(tick=a.tick,estimate=a.goal-x[1]/5.,error=x[1]/5.,trim=a.reduce,
            speedClipped=bool(abs(x[1])>=1.6),optical=a.verified,count=len(a.seen),
            distance=a.motion(0.)-a.position if a.track else None,reason=a.reason,
            learnedShiftMM=a.shift_m*1000.,active=a.start is not None,
            entryDecision=a.decisions[-1] if a.decisions and a.decisions[-1][0]==a.tick else None)
        trail.append(event)
    result=simulate(row['scene'],'forge',trace)
    assert json.loads(json.dumps(result,default=lambda x:x.item()))==row['runs']['forge']
    tick=next((i for i,r in enumerate(trail) if r['reason']),len(trail)-1)
    a=trail[tick]
    return dict(name=row['scene']['name'],goal=row['scene']['speed'],trigger=a,
        timeToImpact=result['end']['t']-.02*tick,history=trail[max(tick-24,0):tick],
        contact=result['contacts'],alsoMissed=[k for k,v in row['runs'].items() if missed(v)],
        completed=[k for k,v in row['runs'].items() if v['fast']])

def main():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    out=[inspect(r) for r in rows if missed(r['runs']['forge'])]
    def times(v):return [a['t'] for a in v['actions']]
    offsets=[r['scene']['name'] for r in rows if times(r['runs']['forge'])!=times(r['runs']['fixed_lead'])]
    save('misses',dict(cases=out,changedRequestTimes=offsets))
    for r in out:
        a=r['trigger']
        print(r['name'],a['reason'],round(a['error'],4),round(r['timeToImpact'],3),a['entryDecision'],r['completed'])
    print('changed start schedules',len(offsets))

if __name__=='__main__':main()
