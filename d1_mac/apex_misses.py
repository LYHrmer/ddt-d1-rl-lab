"""Post-test reconstruction of missed transitions. Observer cannot issue commands."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from .cedar_audit import ContactClock
from .apex_eval import simulate,check,read,save
from .span_review import missed

def replay(row):
    scene=row['scene'];ref=row['runs']['apex']
    frames=[];clocks=[]
    def install(world,actor,first):
        if not first:return
        clocks.append(ContactClock(world))
        update=actor.update
        def measured(view,*packet):
            u=update(view,*packet)
            frames.append(dict(t=actor.tick,gru=actor.start is not None,stage=actor.stage,
                verified=actor.verified,preview=len(actor.preview),seen=len(actor.seen),
                d=None if not view else view['distance'],v=float(packet[1]),
                guard=actor.reason,braking=actor.braking))
            return u
        actor.update=measured
    actual=simulate(scene,'apex',install)
    assert json.loads(json.dumps(actual,default=lambda x:x.item()))==ref
    assert clocks[0].summary(ref['actions'])==row['audit']['apex']['flight']
    start=1+round(ref['actions'][-1]['t']*50) if ref['actions'] else 1
    trigger=next((r for r in frames if r['guard']),None)
    release=next((r for r in frames if r['t']>=start and not r['gru']),None)
    span=[r for r in frames if r['t']>=start]
    return dict(name=scene['name'],index=ref['contacts'][0][0],first=ref['contacts'][0][1],
           tHit=frames[-1]['t'],reason=ref['reason'],brake=trigger,release=release if ref['actions'] else None,
           prev=ref['actions'][-1] if ref['actions'] else None,stillActive=frames[-1]['gru'],
           clips=clocks[0].spans,others={k:[r['state'],r['fast'],missed(r)] for k,r in row['runs'].items()},
           frames=span)

def main():
    check()
    rows=[r for split in ('test','stress') for r in read(split)['rows'] if missed(r['runs']['apex'])]
    with ProcessPoolExecutor(2) as pool:data=list(pool.map(replay,rows))
    count=Counter(item['reason'] or ('active' if item['stillActive'] else 'cruise') for item in data)
    save('misses',dict(count=count,rows=data))
    print(count)

if __name__=='__main__':main()
