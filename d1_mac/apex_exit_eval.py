"""Second, disjoint experiment. The Apex deployment and primary results stay frozen."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from copy import deepcopy
import hashlib,sys,time
from . import apex_eval as parent
from .apex_data import ROOT,read,save
from .apex_exit_course import samples
from .apex_exit import Handoff
from .apex_trial import run
from .span_stop import stopped,sustain
from .axis_eval import describe
from .kite_review import outcomes

ARMS=('handoff','apex','timeout_exit','kite','rule','direct','vista','matched','option_mean')
TESTS=('test','stress','brake','pair_stop')

def digest():
    parent.check()
    folder=ROOT.parent.parent
    paths=[folder/'APEX_EXIT_PROTOCOL.md',folder/'apex_exit.py']
    paths+=[folder/('apex_exit_'+s+'.py') for s in ('course','fit','means','eval')]
    paths+=[ROOT/(s+'.json') for s in ('lock','exit_actor','exit_train','exit_dev','exit_means')]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

@lru_cache(None)
def net(key):
    w=dict(read('actor'),terminal=read('exit_actor'))
    if key in ('matched','option_mean'):w['base']=dict(w['base'],averages=read('exit_means'))
    return w

def simulate(s,k,trace=None):
    if k in ('handoff','timeout_exit','matched','option_mean'):return run(s,net(k),k,trace,True,Handoff)
    return parent.simulate(s,k,trace)

def one(job):
    s,k,brake=job
    env=[]
    def hook(world,actor,first):
        if first:env.extend([world,actor])
    r=simulate(s,k,hook if brake else None)
    if not brake:return r,None
    return deepcopy(r),sustain(*env,r)

def stats(rows,brake=False):
    out=describe([dict(runs={('axis' if k=='handoff' else k):v for k,v in r['runs'].items()}) for r in rows],brake)
    out['handoff']=out.pop('axis')
    for key,d in out.items():
        for v in [d['rate'],*d['common'].values()]:v['handoff']=v.pop('axis')
        d.update(outcomes(rows,key))
    return out

def evaluate(key,pool):
    assert digest()==read('exit_lock')
    if (ROOT/('exit_'+key+'.json')).exists():raise RuntimeError(key)
    scenes=list(samples(key))
    brake=key in ('brake','pair_stop')
    begin=time.monotonic()
    it=iter(pool.map(one,[(s,k,brake) for s in scenes for k in ARMS]))
    rows=[]
    for i,s in enumerate(scenes):
        r=dict(scene=s,runs={},holds={})
        for k in ARMS:
            result,h=next(it)
            r['runs'][k]=result
            if brake:r['holds'][k]=h
        rows.append(r)
        if (i+1)%16==0:print(key,i+1,round(time.monotonic()-begin),flush=True)
    summary=stats(rows,brake)
    if brake:
        for k in ARMS:summary[k]['strictStop']=sum(stopped(r,k,key=='pair_stop') for r in rows)
    assert digest()==read('exit_lock')
    save('exit_'+key,dict(rows=rows,stats=summary,lock=digest()))
    print(key,[summary[k].get('strictStop',summary[k]['ok']) for k in ARMS],flush=True)

def report():
    data={k:read('exit_'+k) for k in TESTS}
    assert all(v['lock']==digest() for v in data.values())
    stress=data['stress']['rows']
    rows=data['test']['rows']+stress
    results=stats(rows)
    p=0.
    for j,k in enumerate(sorted(ARMS[1:],key=lambda m:results[m]['p'])):
        p=max(p,min(1.,(len(ARMS)-1-j)*results[k]['p']))
        results[k]['holm']=p
    save('exit_summary',dict(all=results,low=stats([r for r in stress if r['scene']['speed']<=1.94]),
          high=stats([r for r in stress if r['scene']['speed']>=2.235]),**{k:v['stats'] for k,v in data.items()}))
    print('report',[results[m]['ok'] for m in ARMS],flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for key in sys.argv[1:]:
            if key=='lock':
                if (ROOT/'exit_lock.json').exists():assert read('exit_lock')==digest()
                else:
                    assert not any((ROOT/('exit_'+k+'.json')).exists() for k in TESTS)
                    save('exit_lock',digest())
                print('exit locked',flush=True)
            elif key=='report':report()
            elif key in TESTS:evaluate(key,pool)
            else:raise ValueError(key)
