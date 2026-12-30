"""Paired policy improvement from complete OEM episodes, no simulator labels at deployment."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os,sys,time
import numpy as np
from . import cedar_data
from .vista_data import save,read,ROOT
from .vista_policy import basis
from .vista_course import courses
from .vista_trial import run
from .span_stop import stopped,sustain


@lru_cache(None)
def initial():
    return dict(motor=cedar_data.read('actor'),reach=[0.,0.,.22,0.,0.,0.,0.])


def episode(scene,net,arm='vista',force=None,hold=False):
    ctx=[]
    def start(s,a,first):
        if first:
            ctx.extend([s,a])
            if force:a.explore=force
    r=run(scene,net,arm,start,True)
    pair=len(scene['sequence'])==2
    stand=sustain(*ctx,r) if hold else {}
    ok=stopped(dict(scene=scene,runs=dict(a=r),holds=dict(a=stand)),'a',pair) if hold else r['fast']
    passed=0
    for l in r['rails']:
        if not (l.get('over') and l['airAtCentre'] and l['speed'] is not None and l['speed']>=1.8
                and l['air']>100 and l['gap']>0.):break
        passed+=1
    return dict(ok=bool(ok),n=passed,reason=r['reason'],state=r['state'],contacts=r['contacts'][:1],
        gap=[round(min(g),5) for g in r['bodyMin']],stop=r['brake'],hold=stand,
        times=[round(a['t'],2) for a in r['actions']],energy=round(r['end']['joules'],3),
        peak=round(r['peak'],5),cost=round(r['recovery'],6),choices=r['choices'])


def explore(job):
    scene,i,stop=job
    net=initial()
    # The baseline and every intervention see identical packets through the
    # anchor. Only an action, never a feature, is overwritten on that packet.
    trace=[]
    def sense(name,x,t,j):
        trace.append([name,x,t,j])
        return -1.
    base=episode(scene,net,force=sense,hold=stop)
    trials=[]
    rng=np.random.default_rng(732167+i)
    for action in ('stop','jump'):
        options=[k for k,a in enumerate(trace) if a[0]==action]
        if not options:continue
        if action=='stop':
            j=max(trace[k][3] for k in options)
            opts=[k for k in options if trace[k][3]==j]
            # Stratify rare narrow returns in data collection only.
            narrow=[k for k in options if trace[k][1][12]<.85]
            if narrow and i%5!=0 and not stop:opts=narrow
            aim=rng.choice([2.8,2.6,2.4,2.2,2.0]) if stop else rng.uniform(1.15,2.85)
            anchors=[min(opts,key=lambda k:abs(trace[k][1][20]-aim))]
        elif stop:continue
        else:
            # Include recovery/late approaches, and both 20 ms and 40 ms advances.
            j=int(rng.choice(sorted(set(trace[k][3] for k in options))))
            opts=[k for k in options if trace[k][3]==j]
            anchors=sorted(set([opts[0],opts[-1]]))
        for k in anchors:
            a,x,t,j=trace[k]
            counter=[]
            def fork(name,x,t,j):
                n=len(counter)
                if n<=k:assert trace[n]==[name,x,t,j]
                counter.append(t)
                return 1. if n==k else -1.
            alt=episode(scene,net,force=fork,hold=stop)
            assert len(counter)>k
            if a=='jump':assert alt['times'][j]!=base['times'][j] if len(base['times'])>j else len(alt['times'])>j
            trials.append(dict(action=a,x=x,t=t,j=j,result=alt))
    return dict(name=scene['name'],noise=scene['noise'],stop=stop,base=base,trials=trials)


def collect(pool):
    jobs=[]
    for k in ['train','stop_train']:
        for i,s in enumerate(courses(k)):jobs.append((s,i,k=='stop_train'))
    rows=[]
    start=time.monotonic()
    for row in pool.map(explore,jobs):
        rows.append(row)
        if len(rows)%16==0:
            print(len(rows),round(time.monotonic()-start),flush=True)
            save('pairs',rows)
    save('pairs',rows)


if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed study')
    with ProcessPoolExecutor(int(os.environ.get('D1_VISTA_WORKERS','7'))) as pool:
        if sys.argv[1]=='collect':collect(pool)
