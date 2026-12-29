"""Paired sensory-prefix intervention on the first observed successor."""
from concurrent.futures import ProcessPoolExecutor
from .cedar_eval import check,read,save,actor
from .cedar_trial import run
from .cedar_course import courses
import os,time,hashlib,json


def branch(scene,choice,trace=None):
    actors=[]
    def inspect(s,a,first):
        if first:actors.append(a)
        if trace:trace(s,a,first)
    r=run(scene,dict(actor('cedar'),force=choice),'branch',inspect)
    a=actors[0]
    return r,a


def paired(scene):
    trials=[];windows=[]
    item=dict(name=scene['name'],scene=scene)
    saved=None
    for j in range(3):
        r,a=branch(scene,j)
        if a.branch_tick is None:
            assert j==0
            return dict(item,state=r['state'],reason=r['reason'],contacts=r['contacts'])
        first=a.branch_tick-1
        prefix=[a.before,[v['issued'] for v in a.effects[:first]]]
        if j==0:
            saved=prefix
            item.update(tick=first+1,x=a.before[1],h=a.before[2],sha=hashlib.sha256(json.dumps(prefix).encode()).hexdigest())
        assert prefix==saved
        e=a.effects[first:first+16]
        if j==0:assert all(v['gate']==0 for v in e)
        windows.append([dict(tick=v['tick'],stage=v['stage'],gate=v['gate'],u=v['u'],q=v['q']) for v in e])
        trials.append(r)
    return dict(item,runs=trials,windows=windows)


if __name__=='__main__':
    check()
    t=time.time()
    data=[]
    with ProcessPoolExecutor(int(os.environ.get('D1_CEDAR_WORKERS','2'))) as pool:
        for r in pool.map(paired,courses('probe')):
            data.append(r)
            if len(data)%8==0:print(len(data),sum('runs' in v for v in data),round(time.time()-t),flush=True)
    check()
    save('probe',data)
