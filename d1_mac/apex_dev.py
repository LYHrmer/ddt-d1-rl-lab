"""Development-only selection. All arms face identical physics and stop checks."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from collections import Counter
from copy import deepcopy
import time
import numpy as np
from .apex_data import read,save,ROOT
from .apex_trial import run
from .apex_course import courses,practice
from .span_stop import stopped,sustain

BLENDS={'return':[0.,0.],'mixed':[1.65,.245],'margin':[3.2,.105],'soft':[.35,.47]}

@lru_cache(None)
def models():
    net=read('critic')
    options={k:dict(net,blend=b,smooth=False) for k,b in BLENDS.items()}
    for i,m in enumerate(net['actions']):
        options['fixed'+str(i)]=dict(base=net['base'],force=m)
    options['smooth']=dict(options['mixed'],smooth=True)
    options['fixed_smooth']=dict(options['fixed6'],smooth=True)
    return options

def one(job):
    s,k,stop=job
    env=[]
    def capture(world,a,first):
        if first:env.extend([world,a])
    r=run(s,models()[k],trace=capture if stop else None)
    ok=r['fast']
    if stop:
        snap=deepcopy(r)
        hold=sustain(*env,r)
        ok=stopped(dict(scene=s,runs={k:snap},holds={k:hold}),k,len(s['sequence'])>1)
    return dict(key=k,name=s['name'],state=r['state'],passed=ok,stop=stop,contacts=r['contacts'],
                choices=[e[1] for e in r['decisions']],energy=r['end']['joules'])

def develop(pool):
    start=time.monotonic()
    scenes=list(courses('dev'))+list(practice('validate'))+list(courses('stop_dev'))
    opts=models()
    jobs=[(s,k,i>=88) for i,s in enumerate(scenes) for k in opts]
    runs={k:[] for k in opts}
    for i,row in enumerate(pool.map(one,jobs)):
        runs[row['key']].append(row)
        if (i+1)%(len(opts)*8)==0:
            print('development',(i+1)//len(opts),round(time.monotonic()-start),flush=True)
    save('dev',runs)
    common=[j for j in range(88) if all(v[j]['passed'] for v in runs.values())]
    stats={}
    for k,v in runs.items():
        counts=Counter(g['state'] for g in v)
        unsafe=sum(counts[m] for m in ('collision','fallen','unstopped'))
        tests,low,stop=(sum(g['passed'] for g in subset) for subset in (v[:64],v[64:88],v[88:]))
        score=tests+low+stop-.75*unsafe
        stats[k]=dict(tests=tests,low=low,stop=stop,states=counts,score=score,n=len(common),
                      joules=float(np.mean([v[i]['energy'] for i in common])) if common else 0.)
    def key(k):
        t=stats[k]
        return t['score'],t['stop'],t['low'],-t['joules']
    best=max((k for k in opts if not k.startswith('fixed')),key=key)
    const=max((k for k in opts if k.startswith('fixed')),key=key)
    save('selection',dict(stats=stats,actor=best,constant=const,common=common))
    save('final',dict(opts[best],fixed=opts[const]['force'],fixedSmooth=opts[const].get('smooth',False)))
    print(stats,best,const,flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(8) as pool:develop(pool)
