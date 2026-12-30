"""Matched Monte Carlo interventions with a shared observed state per course."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time
from .apex_course import practice
from .apex_data import read,save,ROOT
from .apex_trial import run
from .apex_policy import Apex
from .kite_data import read as prior
from .cedar_audit import ContactClock

ACTIONS=[[0,0,0,0],[0,-.43,0,0],[-.084,-.43,0,0],[.14,-.43,0,0],
         [-.105,0,0,0],[.19,-.55,-.09,.18],[-.03,-.48,-.08,.26]]

@lru_cache(None)
def parent():return prior('actor')

class Intervene(Apex):
    def decide(self,f):
        return self.apex['force'] if len(self.decisions)==self.apex['target'] else ACTIONS[0]

def fork(job):
    s,j,k=job
    watch=[]
    def hook(world,a,first):
        if first:watch.append(ContactClock(world))
    r=run(s,dict(base=parent(),force=ACTIONS[k],target=j),'sample',hook,True,Intervene)
    flights=watch[0].summary(r['actions'])
    decision=r['decisions'][j] if j<len(r['decisions']) else None
    rail=r['rails'][j]
    ok=bool(not any(c[0]==j for c in r['contacts']) and rail.get('over',False) and rail['airAtCentre'] and rail['gap']>0 and rail['air']>100 and
            rail['speed'] is not None and rail['speed']>=1.8)
    return dict(k=k,decision=decision,fast=r['fast'],over=ok,state=r['state'],contacts=r['contacts'],
                energy=r['end']['joules'],gap=r['bodyMin'][j],peak=r['peak'],recovery=r['recovery'],
                flight=flights[j] if j<len(flights) else None)

def collect(pool):
    scenes=list(practice('train'))
    jobs=[(s,int(len(s['sequence'])>=2 and i%2==1),k) for i,s in enumerate(scenes) for k in range(len(ACTIONS))]
    it=iter(pool.map(fork,jobs))
    results=[]
    start=time.monotonic()
    for i,s in enumerate(scenes):
        runs=[next(it) for _ in ACTIONS]
        common=[(r['decision'][::2] if r['decision'] else None) for r in runs]
        assert all(t==common[0] for t in common),s['name']
        results.append(dict(name=s['name'],j=jobs[i*len(ACTIONS)][1],state=common[0],runs=runs))
        if (i+1)%16==0:
            save('branches',results)
            print(i+1,sum(bool(g['state']) for g in results),
                [sum(g['runs'][k]['fast'] for g in results) for k in range(len(ACTIONS))],
                round(time.monotonic()-start),flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(8) as pool:collect(pool)
