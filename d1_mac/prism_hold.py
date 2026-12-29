"""Supplemental parity runner for historical brake traces.

The frozen old_brake job compared Vault's two-second trace to six-second
telemetry. Do not edit the frozen files or skip any equality check. Replay
both holds from the same latched stop and require exact historical equality.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from .prism_eval import check,read,save,previous,simulate,describe,evaluate


def audit(old):
    scene=old['scene']
    kept=[]
    def capture(s,a,first):
        if first:kept.extend((s,a))
    base=simulate(scene,'vault',capture)
    before=deepcopy(base)
    hold=previous.extend(*kept,base)
    # Vault's old wheelMin field was a live reference, like rails. Record
    # both snapshots and reconstruct that field from the four-limb log.
    after=deepcopy(base)
    after['wheelMin']=[v[:2] for v in after['bodyMin']]
    reference=old['runs']['vault']
    assert {k:v for k,v in after.items() if k!='bodyMin'}==reference,scene['name']
    assert old['hold']==hold,scene['name']
    result,aux=evaluate((scene,'prism','old_brake'))
    return dict(scene=scene,runs=dict(prism=result,vault=before),hold=aux['hold'],vaultHold=hold,
                sixSecondDiff={k:[before[k],after[k]] for k in reference if before[k]!=after[k]})


if __name__=='__main__':
    check()
    rows=[r for k in ('old_brake','brake') for r in previous.read(k)['rows']]
    with ProcessPoolExecutor(4) as pool:
        data=list(pool.map(audit,rows))
    check()
    changed=[r['scene']['name'] for r in data if r['sixSecondDiff']]
    assert changed and changed[0]=='keel_brake22'
    save('old_brake',dict(lock=read('lock'),rows=data,stats=describe(data,True),
                         runner='prism_hold.py',mismatchedAtTwoSeconds=changed))
    print('Exact matches including hold',len(data),'differing 2s and 6s records',changed)
