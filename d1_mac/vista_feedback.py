"""Additional diagnostic defined after the regular test. Uses a separate, unopened probe stream."""
import hashlib,sys,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .vista_data import read,save,ROOT
from .vista_eval import check,describe
from .vista_course import courses
from .vista_trial import run
from .span_review import type_of
from functools import lru_cache

ARMS=('vista','phase_mean','constant_mean','rule')


@lru_cache(None)
def weights():
    return read('actor')


def phase(a):
    # Only the current internal reference phase, never the terrain or true motion.
    return 0 if a.phase<0 else min(64,1+int(a.phase))


def record(scene):
    n=np.zeros(65)
    sums=np.zeros((65,12))
    def trace(s,a,first):
        if not first:return
        def collect(x,y):
            if a.reason:return
            k=phase(a)
            n[k]+=1
            sums[k]+=y[:12]
        a.record=collect
    run(scene,weights(),'vista',trace,False)
    return scene['name'],n,sums


def fit(pool):
    check()
    assert not (ROOT/'feedback_lock.json').exists() and not (ROOT/'feedback.json').exists()
    scenes=list(courses('train'))[:96]
    rows=list(pool.map(record,scenes))
    n=np.sum([r[1] for r in rows],axis=0)
    sums=np.sum([r[2] for r in rows],axis=0)
    constant=sums.sum(0)/n.sum()
    bank=np.divide(sums,n[:,None],out=np.tile(constant,(len(n),1)),where=n[:,None]>0)
    save('means',dict(names=[r[0] for r in rows],samples=n.tolist(),phase_mean=bank.tolist(),
                      constant_mean=constant.tolist()))
    save('feedback_lock',digest())


def digest():
    files=[ROOT/'means.json',ROOT/'lock.json',ROOT.parent.parent/'vista_feedback.py']
    return dict(sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        arms=list(ARMS),fit='first 96 train',split='probe',primary='vista vs phase_mean, exploratory')


def simulate(job):
    scene,arm=job
    batch=read('means')
    err=np.zeros(12);magnitude=np.zeros(12)
    count=0
    def trace(s,a,first):
        if not first:return
        original=a.accept
        def replace(x,y):
            nonlocal count
            # The only intervention: replace the 12 motion outputs before
            # projection. Keep the learned stop critic and safety ramp intact.
            if not a.reason:
                k=phase(a)
                ref=np.asarray(batch['phase_mean'][k])
                if arm=='vista':
                    err[:]+=(y[:12]-ref)**2
                    magnitude[:]+=y[:12]**2
                    count+=1
                elif arm=='phase_mean':y[:12]=ref
                else:y[:12]=batch['constant_mean']
            original(x,y)
        a.collect=replace
    if arm=='rule':r=run(scene,read('rule'),'rule')
    else:r=run(scene,weights(),'vista',trace)
    return r,dict(samples=count,err=err.tolist(),magnitude=magnitude.tolist())


def probe(pool):
    check()
    assert read('feedback_lock')==digest() and not (ROOT/'feedback.json').exists()
    scenes=list(courses('probe'))
    assert not set(read('means')['names'])&{s['name'] for s in scenes}
    it=iter(pool.map(simulate,[(s,k) for s in scenes for k in ARMS]))
    rows=[]
    for s in scenes:
        row=dict(scene=s,runs={})
        for m in ARMS:
            r,a=next(it)
            row['runs'][m]=r
            if m=='vista':row['residual']=a
        rows.append(row)
        if len(rows)%8==0:print('probe',len(rows),flush=True)
    stats=describe(rows)
    signal=sum(np.array(r['residual']['magnitude']) for r in rows)
    error=sum(np.array(r['residual']['err']) for r in rows)
    rel=np.sqrt(error/np.maximum(signal,1.e-20)).tolist()
    check()
    assert read('feedback_lock')==digest()
    save('feedback',dict(lock=digest(),rows=rows,stats=stats,relativeRMS=rel))
    print([(m,g['success'],g['wins'],g['losses'],g['p']) for m,g in stats.items()])


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_DIAG_WORKERS','2'))) as pool:
        if 'fit' in sys.argv[1:]:fit(pool)
        if 'probe' in sys.argv[1:]:probe(pool)
