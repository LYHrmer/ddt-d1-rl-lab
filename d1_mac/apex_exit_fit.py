"""One-class fit on policy exits. Choose a radius using new development returns."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from copy import deepcopy
from .apex_exit import Apex,Handoff,posture
from .apex_exit_course import samples
from .apex_trial import run
from .apex_data import read,save,ROOT
from .apex_eval import check
from .span_stop import sustain,stopped
import numpy as np
import sys

@lru_cache(None)
def base():return read('actor')

class Observe(Apex):
    def motor(self,x):
        start=self.start
        u=super().motor(x)
        if u is None:
            self.events[-1].update(exitVector=posture(x).tolist())
        return u

def record(s):
    r=run(s,base(),'record',controller=Observe)
    return dict(name=s['name'],state=r['state'],fast=r['fast'],hits=r['contacts'],
        exits=[[a['duration'],a['exitVector']] for a in r['actions'] if 'exitVector' in a])

def fit(pool):
    rows=list(pool.map(record,samples('train')))
    duration,x=zip(*(p for r in rows for p in r['exits']))
    x=np.array(x)
    mu=np.median(x,axis=0)
    scale=1./np.maximum(.026,np.median(np.abs(x-mu),axis=0)*1.4826)
    raw=np.sqrt(np.mean(((x-mu)*scale)**2,axis=1))
    terminal=dict(mu=mu.tolist(),scale=scale.tolist(),median=int(np.median(duration)),
        distribution=np.percentile(raw,[10,25,50,75,90,95]).tolist(),n=len(x))
    save('exit_train',dict(rows=rows,terminal=terminal))
    print('fit',len(x),terminal,flush=True)

@lru_cache(None)
def settings():return read('exit_train')['terminal']

def evaluate(job):
    s,radius,brake=job
    scene=[]
    def capture(world,actor,first):
        if first:scene.extend([world,actor])
    mode='timeout_exit' if radius<0 else 'handoff'
    r=run(s,dict(base(),terminal=dict(settings(),radius=radius)),mode,capture,True,Handoff)
    ok=r['fast']
    if brake:
        snap=deepcopy(r)
        ok=stopped(dict(scene=s,runs={mode:snap},holds={mode:sustain(*scene,r)}),mode,len(s['sequence'])>1)
    return dict(name=s['name'],state=r['state'],ok=ok,contacts=r['contacts'],energy=r['end']['joules'],
                exits=sum('handoff' in e for e in r['actions']))

def develop(pool):
    scenes=list(samples('dev'))+list(samples('stop_dev'))
    radii=[0.,-1.,.75,1.25,2.,3.]
    logs=[];stats=[]
    for radius in radii:
        v=list(pool.map(evaluate,[(s,radius,i>=64) for i,s in enumerate(scenes)]))
        logs.append(v)
        passed=sum(g['ok'] for g in v[:64]);stop=sum(g['ok'] for g in v[64:])
        risk=sum(g['state'] in ('collision','fallen','unstopped') for g in v)
        stats.append(dict(radius=radius,passed=passed,stop=stop,risk=risk,exits=sum(g['exits'] for g in v),
                          score=passed+stop-.75*risk))
        print('dev',stats[-1],flush=True)
    common=[j for j in range(64) if all(v[j]['ok'] for v in logs)]
    for t,v in zip(stats,logs):t['cost']=sum(v[j]['energy'] for j in common)
    best=max(stats[2:],key=lambda g:(g['score'],g['stop'],-g['cost']))
    save('exit_dev',dict(rows=logs,stats=stats,selected=best))
    save('exit_actor',dict(settings(),radius=best['radius']))

if __name__=='__main__':
    check()
    if (ROOT/'exit_lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(4) as pool:
        for name in sys.argv[1:]:
            {'train':fit,'dev':develop}[name](pool)
