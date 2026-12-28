"""Full-start stair trials and read-only measurements of the first 160 ms after release."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from .grip_feedback import Feedback,ROOT as PRIOR
from .train_feedback import history,measure
from .reserve_cases import fresh
from .select_phase import save

ROOT=PRIOR.parent/'stair_settle'
SEED=1173922
WINDOW=8
KEYS=('batch','group','index','domain','start','end','onset_s','duration_s')
GUARDS=['V14','Old-V54','Old-V60','Old-CL48','Old-NV43','Old-HV10','Old-FV79']


def archive():
    data=json.loads((PRIOR/'blind.json').read_text())['rows']
    rows={}
    for c in data:
        k=('V' if c['group']=='moving' else 'L')+str(c['index'])
        rows[k]=dict({n:c[n] for n in KEYS},name=k,prior=c['current'],
                     loss=c['previous']['passed'] and not c['current']['passed'])
    older=history()
    for k in GUARDS[1:]:
        c=older[k[4:]]
        rows[k]=dict({n:c[n] for n in KEYS},name=k,loss=False)
    assert sum(c['loss'] for c in rows.values())==15
    return rows


def independent():
    used={json.dumps(c['domain'],sort_keys=True) for c in [*archive().values(),*history().values()]}
    for c in fresh(SEED,n=96):
        k=json.dumps(c['domain'],sort_keys=True)
        if k in used:raise ValueError('Overlapping trial')
        used.add(k)
        yield dict(c,name=('NV' if c['group']=='moving' else 'NL')+str(c['index']),batch='settle')


def audit(c,actor,**kwargs):
    ages=[]
    stamps=[]
    support=[]
    class Observer(actor):
        def step(self,body,speed,edges,delta,axle,force):
            was=self.in_recovery
            u=super().step(body,speed,edges,delta,axle,force)
            i=len(support)
            if self.in_recovery and not was:stamps.append(i)
            if self.checked and was and not self.in_recovery:ages.append(i)
            for j,contact in enumerate(self.contact_phase):
                if not contact and max(abs(u[j*3:j*3+3]-self.applied_margin[j*3:j*3+3]))>1e-8:
                    raise ValueError('Unloaded axle received a correction')
            lf,lr=sum(force[:2]),sum(force[2:])
            support.append((lf/(lf+lr) if lf+lr>=56 else None,lf+lr))
            return u
    result,a=measure(c,Observer,**kwargs)
    rapid=0
    jumps=[]
    unloaded=frames=0
    for k in ages:
        rapid+=int(any(k<j<=k+WINDOW for j in stamps))
        for i in range(k,min(k+WINDOW,len(support))):
            current=support[i][0]
            prior=support[i-1][0] if i else None
            frames+=1
            if current is None:unloaded+=1
            elif prior is not None:jumps.append(abs(current-prior))
    stats=dict(entered=a.entries,exits=a.exits,reentries=a.reentries,forced=a.forced_exits,
               rapid=rapid,frames=frames,unloaded=unloaded,changes=a.changes,
               transitions=len(jumps),total_jump=float(sum(jumps)),active=a.active_ticks,
               checks=a.checks,max_jump=float(max(jumps,default=0.)),release_ticks=ages,entry_ticks=stamps)
    return result,stats


def reference(c):
    result,events=audit(c,Feedback)
    if 'prior' in c and c['prior']!=result:raise ValueError(c['name'])
    return dict({k:c[k] for k in KEYS},name=c['name'],previous=result,before=events)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for split,source in [('development',archive().values()),('independent',list(independent()))]:
            rows=[]
            for r in pool.map(reference,source):
                rows.append(r)
                if len(rows)%48==0:print(split,len(rows),flush=True)
            save(args.work/(split+'.json'),rows)
