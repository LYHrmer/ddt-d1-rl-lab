"""Post-lock diagnostic. Disable only the added ten launch coefficients.
The pre-registered no_timing control also disables Vault.choose's correction.
Neither this additional analysis nor its outputs participate in selection.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from .kite_eval import check,actor,describe,read,save,ROOT
from .kite_trial import run
from .cedar_audit import ContactClock

def measure(row):
    scene=row['scene']
    clock=[]
    def hook(s,a,first):
        if first:clock.append(ContactClock(s))
    fixed=deepcopy(actor('kite'))
    fixed['route'][0]=[0.]*10
    case=run(scene,fixed,'kite',hook)
    r=row['runs']['kite']
    starts=clock[0].summary(case['actions'])
    full=row['audit']['kite']['flight']
    if not any(e['lead'] for e in r['actions']):
        # Scores must change by construction. Compare every physical and
        # decision field including tick, spare range and launch decisions.
        assert all(score==0. for tick,spare,score in case['proposals'])
        assert [v[:2] for v in case['proposals']]==[v[:2] for v in r['proposals']]
        assert dict(case,proposals=r['proposals'])==r and starts==full,scene['name']
    if r['actions'] and not r['actions'][0]['lead']:
        assert starts[0]==full[0],scene['name']
    return dict(scene=scene,runs=dict(kite=r,zero_lead=case),audit=dict(kite=dict(flight=full),zero_lead=dict(flight=starts)))

if __name__=='__main__':
    check()
    assert not (ROOT/'timing.json').exists()
    jobs=[r for key in ('test','stress') for r in read(key)['rows']]
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(measure,jobs))
    check()
    stats=describe(rows)
    changed=[r['scene']['name'] for r in rows if r['audit']['kite']!=r['audit']['zero_lead']]
    save('timing',dict(postHoc=True,lock=read('lock'),rows=rows,stats=stats,flightChanges=changed))
    print(stats['zero_lead']['success'],len(changed))
