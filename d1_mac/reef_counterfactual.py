"""After locking: retry every regression failure with alternative joint actions.
This is an actuator reachability diagnostic, not a release score or training source.
"""
from concurrent.futures import ProcessPoolExecutor
from .reef_policy import Reef,ROOT
from .reef_eval import read,digest,save,trial


def investigate(g):
    scene=g['scene']
    base=g['runs']['reef']
    k=scene['decision']
    result=dict(name=base['name'],selected=base['options'],runs=[])
    if len(base['events'])<=k:
        return result
    e=base['events'][k]
    for j in range(16):
        a,index=3+j//8,j%8
        if (a,index)==(e['a'],e['profile']):
            r=base
        else:
            r=trial(scene,Reef((k,a,index)))
        f=r['events'][k]
        assert (f['obs'],f['sweep'],f['wall'])==(e['obs'],e['sweep'],e['wall'])
        result['runs'].append(dict(action=a,profile=index,state=r['state'],end=r['end']))
    return result


if __name__=='__main__':
    snapshot=digest()
    assert snapshot==read('lock')
    regress=read('regress')
    assert regress['weights']==snapshot
    todo=[g for g in regress['rows'] if not g['runs']['reef']['passed']]
    out=[]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(investigate,todo):
            out.append(r)
            print(r['name'],sum(x['state']=='finish' for x in r['runs']),flush=True)
    save(ROOT/'counterfactual.json',dict(weights=snapshot,rows=out))
