"""Paired policy search using complete physical returns and a curriculum of real starts."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import sys,time,os
from .forge_data import ROOT,save,read
from .forge_policy import Forge,M,K,SIZE
from .forge_course import courses
from .nova_trial import run
from .nova_eval import actor
from .span_stop import stopped,sustain

SEEDS=(301841,557623,816817)
CHECKS=(12,24,36)
@lru_cache(None)
def basis():
    r=read('basis')
    return {k:r[k] for k in ('centers','width','mean')}

def start():
    return np.r_[np.ravel(basis()['mean']),np.zeros(SIZE-M)]

def model(w):
    return dict(actor('nova'),forge=dict(basis(),weights=list(w)))

def metrics(scene,r,stop=False,hold=None):
    passed=r['fast']
    if stop:passed=stopped(dict(scene=scene,runs={'p':r},holds={'p':hold}),'p',len(scene['sequence'])>1)
    harm=r['state'] in ('collision','fallen','unstopped') or bool(hold and hold['state'] in ('collision','fallen','moved'))
    clean=[];gap=[];speeds=[]
    for i,(rail,parts) in enumerate(zip(r['rails'],r['bodyMin'])):
        ok=bool(rail.get('over') and rail['airAtCentre'] and rail['gap']>0 and rail['air']>100 and
                 rail['speed']>=1.8 and not any(j==i for j,_ in r['contacts']))
        clean.append(ok)
        if ok:
            f,b=min(parts[::2]),min(parts[1::2])
            gap.append(22*min(f,b,.065)+7*(min(f,.07)+min(b,.07)))
    for jump in r['actions'][1:]:speeds.append(abs(jump['speed']-scene['speed']))
    n=len(clean)
    # A failed rail never receives unearned clearance. Failed short routes
    # cannot win by using less energy than successful ones.
    score=7*int(passed)-5*int(harm)-3*int(r['state']=='fallen')+3*sum(clean)+sum(gap)
    score-=3.*r['peak']+5.*r['recovery']+7*sum(speeds)
    if r['contacts'] and r['contacts'][0][0]>=len(r['actions']):score-=2.
    return dict(name=scene['name'],ok=bool(passed),harm=harm,state=r['state'],reason=r['reason'],
           hits=r['contacts'],clean=clean,energy=r['end']['joules'],score=float(score),
           speedError=speeds,peak=r['peak'],gaps=r['bodyMin'],hold=hold)

def trial(job):
    s,w,stop=job
    box=[]
    def attach(env,a,init):
        if init:box.extend([env,a])
    r=run(s,model(w),'forge',attach,True,Forge)
    hold=sustain(*box,r) if stop else None
    return metrics(s,r,stop,hold)

def scale():
    # Normalized position / rate channels, then IMU feedback,
    # request distance, cruise velocity feedback and release.
    return np.r_[np.tile([.081,.080,.19,.094,.085,.20],K),
       np.outer([.014,.015,.052,.017,.016,.055],[1.,.64,.36,1.]).ravel(),
       [.006,.005,.008,.003,.004,.004,.003,.005,.005],
       [.24,.21,.53,.2,.22,.12,.38,.20,.20],[.26,.35,.25,.21]]

def one(s):
    return dict(s,sequence=s['sequence'][:1],motions=s['motions'][:1],surfaces=[],
                impulses=[r for r in s['impulses'] if r[0]<s['sequence'][0]['x']+.6])

def train(pool,seed):
    rng=np.random.default_rng(seed)
    train=list(courses('train'))
    stops=list(courses('stop_train'))
    low=[s for s in train if s['speed']<1.94]
    high=[s for s in train if s['speed']>2.235]
    middle=[s for s in train if 1.94<=s['speed']<=2.235]
    def pick(group,n):return [group[j] for j in rng.choice(len(group),n,replace=False)]
    mean=start()
    momentum=np.zeros_like(mean)
    steps=scale()
    log=[];now=time.monotonic()
    for epoch in range(1,37):
        warm=epoch<=12
        if warm:
            rows=[(one(s),False) for s in pick(low,8)+pick(high,4)]
        else:
            rows=[(s,False) for s in pick(low,5)+pick(high,4)+pick(middle,1)]
            rows.extend((s,True) for s in pick([t for t in stops if len(t['sequence'])>1],2))
        unit=steps.copy()
        if warm:unit[-13:]=0.
        else:unit[-13:]*=1.45
        eps=rng.normal(size=(len(rows),SIZE))
        sigma=1. if warm else .64 if epoch<=24 else .42
        jobs=[(s,mean+sg*sigma*e*unit,stop) for (s,stop),e in zip(rows,eps) for sg in (1,-1)]
        results=list(pool.map(trial,jobs))
        def advantage(a,b):
            delta=a['score']-b['score']
            if a['ok'] and b['ok']:
                delta-=.009*(a['energy']-b['energy'])/len(a['clean'])
            return np.tanh(delta/1.2)
        adv=np.array([advantage(a,b) for a,b in zip(results[::2],results[1::2])])
        # Check Accelerate output against an independent accumulation.
        with np.errstate(invalid='ignore',over='ignore',divide='ignore'):
            grad=adv@eps/len(adv)
        np.testing.assert_allclose(grad,np.einsum('i,ij->j',adv,eps)/len(adv),atol=1e-12,rtol=0)
        momentum=.52*momentum+grad
        mean=mean+(.87 if warm else .71)*sigma*unit*momentum
        log.append(dict(epoch=epoch,w=mean.tolist(),sigma=sigma,trials=results))
        if epoch%3==0:
            save('training_'+str(seed),log)
            print(seed,epoch,sum(t['ok'] for t in results),round(np.mean(abs(adv)),2),round(time.monotonic()-now,1),flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(int(os.environ.get('D1_FORGE_WORKERS','7'))) as pool:
        for i in sys.argv[1:]:train(pool,SEEDS[int(i)])
