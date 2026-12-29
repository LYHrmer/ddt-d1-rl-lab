"""Post-lock paired diagnostic of post-landing recovery on the same 11 cm hurdle."""
from concurrent.futures import ProcessPoolExecutor
import hashlib,math
from pathlib import Path
import numpy as np
from .flux_eval import digest,read,save,simulate

SEED=924123
MODES=('flux','fixed','pulse')


def samples():
    rng=np.random.default_rng(SEED)
    for i in range(12):
        x=float(rng.uniform(3.64,4.10))
        rail=dict(x=x,h=.11,d=.04,w=1.56,y=0.,block=0.)
        yield dict(name='settle'+str(i),sequence=[rail],speed=2.1,
                   domain=dict(mass=float(rng.uniform(.94,1.06)),mu=float(rng.uniform(.66,1.12))),
                   impulses=[[x+.56,float(rng.uniform(-55,55)),float(rng.uniform(-7,7)),
                              float(rng.choice([-1,1])*rng.uniform(11,25))]])


def evaluate(scene):
    result={}
    for mode in MODES:
        runs={}
        for name,row in [('clean',dict(scene,impulses=[])),('push',scene)]:
            samples=[]
            def capture(s,a,first):
                if first:return
                p=s.p
                samples.append([float(p.d.qpos[0]),float(p.d.xmat[p.b,8]),float(p.d.qvel[4]),a.phase,
                                bool(p.d.ncon)])
            r=simulate(row,mode,capture)
            k=next(i for i,x in enumerate(samples) if x[0]>scene['sequence'][0]['x']+.445)
            touchdown=next(i for i,x in enumerate(samples) if x[0]>scene['sequence'][0]['x'] and x[-1])
            assert k>=touchdown
            end=next((i for i in range(k,len(samples)) if samples[i][3]<0),None)
            # First sustained 0.2 s interval after force removal. Offline metric only.
            clear=next(i for i,x in enumerate(samples) if x[0]>scene['sequence'][0]['x']+.675)
            check=[x[1]>math.cos(math.radians(2)) and abs(x[2])<.35 for x in samples]
            calm=next((i for i in range(clear,len(samples)-9) if all(check[i:i+10])),None)
            runs[name]=dict(result=r,impact=touchdown,forceTick=k+1,
                            recoveryTicks=None if end is None else end-touchdown,
                            settleAfterClear=None if calm is None else (calm-clear)*.02)
            if name=='clean':prefix=samples[:k+1]
            else:assert samples[:k+1]==prefix
        result[mode]=runs
    return dict(scene=scene,runs=result)


if __name__=='__main__':
    assert read('lock')==digest()
    stamp=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(evaluate,samples()))
    assert stamp==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save('recovery.json',dict(lock=digest(),protocol=stamp,seed=SEED,rows=rows))
    for mode in MODES:
        for arm in ('clean','push'):
            r=[g['runs'][mode][arm] for g in rows]
            ts=[v['recoveryTicks'] for v in r]
            calm=[v['settleAfterClear'] for v in r]
            print(mode,arm,sum(v['result']['fast'] for v in r),ts,np.mean(calm) if None not in calm else calm)
