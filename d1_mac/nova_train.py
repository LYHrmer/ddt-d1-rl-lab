"""Antithetic on-policy search. One perturbation follows an entire route, including stops."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os,sys,time
import numpy as np
from .nova_course import courses
from .nova_trial import run
from .nova_data import read,save,ROOT
from .nova_policy import NG,SIZE
from .span_stop import stopped,sustain
from .vista_select import selection

SEED=39019703
CHECKS=(10,20,32,44,56)
@lru_cache(None)
def base():
    return read('warm')

def make(theta):
    return dict(base(),theta=list(theta))

def trial(job):
    scene,theta,stop=job
    plant=[]
    def capture(s,a,first):
        if first:plant.extend([s,a])
    r=run(scene,make(theta),trace=capture)
    s,a=plant
    hold=sustain(s,a,r) if stop else {}
    good=stopped(dict(scene=scene,runs={'a':r},holds={'a':hold}),'a',len(scene['sequence'])>1) if stop else r['fast']
    hazard=r['state'] in ('collision','fallen','unstopped') or hold.get('state') in ('moved','collision','fallen')
    gap=min(v['gap'] for v in r['rails'])
    cleared=sum(int(l.get('over',False) and l.get('airAtCentre',False) and l['air']>100 and l['gap']>0. and
                    l['speed'] is not None and l['speed']>=1.8) for l in r['rails'])
    energy=r['end']['joules']
    reward=12.*good-7.*hazard-4.*(r['state']=='fallen')+3.*cleared
    reward-=1.7*r['peak']+4.*r['recovery']
    fronts=[min(g[::2]) for g in r['bodyMin'] if min(g)<.4]
    rears=[min(g[1::2]) for g in r['bodyMin'] if min(g)<.4]
    for f,b in zip(fronts,rears):
        # Saturating rewards for the weaker axle, including both shins.
        reward+=18.*min(.055,f,b)+8.*(min(.065,f)+min(.065,b))
    if stop:
        reward+=min(1.5,hold.get('minGap',0.))-.001*energy
        if good and r['reason']=='forecast':reward+=.5
    elif good:reward-=.006*energy/len(r['rails'])
    return dict(name=scene['name'],kind='stop_dev' if stop else 'dev',ok=bool(good),
        state=r['state'],reason=r['reason'],energy=energy,hold=hold,gap=gap,cleared=cleared,
        contacts=r['contacts'],R=float(reward),agency=r['agency'],durations=[e.get('duration') for e in r['actions']])

def scales(epoch):
    gate=np.repeat([.004,.11,.045,.056,.025],16)
    body=np.repeat([.006,.009,.019,.010,.011,.022],20).reshape(6,20)
    # Higher exploration variance on the two leg readouts tracking rear wheel lag.
    # No prescribed sign. Front, rear, thighs, knees, and wheel speeds are independent.
    body[3,7:11]=[.115,.115,.068,.068]
    body[4,7:11]=[.038,.038,.018,.018]
    body[:,[0,14,15,16,18,19]]*=.45
    if epoch<=10:
        gate*=.3
        body[:3]*=.3
        body[5]*=.3
    return np.concatenate([gate,body.ravel()])

def gradients(pool):
    samples=list(courses('train'))
    stops=list(courses('stop_train'))
    info=read('teacher')
    error=np.array([0. if r['fast'] else 1. for r in info])
    rng=np.random.default_rng(SEED)
    mean=np.zeros(SIZE)
    velocity=np.zeros(SIZE)
    start=time.monotonic()
    log=[]
    for epoch in range(1,max(CHECKS)+1):
        def sample(pred,n):
            index=np.array([j for j,s in enumerate(samples) if pred(s)])
            w=error[index]
            p=(.4/len(w)+.6*w/max(w.sum(),1.e-9))
            return list(rng.choice(index,n,replace=False,p=p/p.sum()))
        if epoch<=10:
            ids=sample(lambda s:s['speed']<=1.94,12)
        else:
            ids=sample(lambda s:s['speed']<=1.94,5)
            ids+=sample(lambda s:s['speed']>=2.235 and len(s['sequence'])>=3,5)
            ids+=sample(lambda s:1.94<s['speed']<2.235,2)
        scenes=[(samples[i],False) for i in ids]+[(stops[i],True) for i in rng.choice(len(stops),2,replace=False)]
        eps=rng.standard_normal((len(scenes),SIZE))
        scale=scales(epoch)
        noise=1. if epoch<=20 else .64 if epoch<=40 else .38
        jobs=[(s,mean+sign*noise*scale*e,stop) for (s,stop),e in zip(scenes,eps) for sign in [1,-1]]
        rows=list(pool.map(trial,jobs))
        diff=np.array([u['R']-v['R'] for u,v in zip(rows[::2],rows[1::2])])
        for j,i in enumerate(ids):
            error[i]=.55*error[i]+.225*sum(not r['ok'] for r in rows[j*2:j*2+2])
        advantage=np.tanh(diff/1.35)
        grad=np.einsum('ij,i->j',eps,advantage)/len(scenes)
        velocity=.55*velocity+grad
        mean=.999*mean+(.91 if epoch<=20 else .53)*noise*scale*velocity
        for r,(_,_,stop_task) in zip(rows,jobs):r['kind']='stop_train' if stop_task else 'train'
        log.append(dict(epoch=epoch,theta=mean.tolist(),trials=rows))
        save('training',log)
        print('epoch',epoch,sum(r['ok'] for r in rows),round(float(np.mean(abs(diff))),3),
              np.around(mean[NG+67:NG+71],3),round(time.monotonic()-start,1),flush=True)

def validate(pool):
    log=read('training')
    trials={0:np.zeros(SIZE),**{k:np.asarray(log[k-1]['theta']) for k in CHECKS}}
    scores={}
    for k,t in trials.items():
        jobs=[(s,t,split=='stop_dev') for split in ['dev','stop_dev'] for s in courses(split)]
        rows=list(pool.map(trial,jobs))
        scores[k]=dict(selection(rows),runs=rows)
        save('dev',scores)
        print('dev',k,selection(rows),flush=True)
    best=max(CHECKS,key=lambda k:(scores[k]['score'],scores[k]['fast'],-scores[k]['energy']))
    save('selection',dict(epoch=best,warm=scores[0]['score'],chosen=scores[best]['score']))
    save('final',make(trials[best]))

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(int(os.environ.get('D1_NOVA_WORKERS','8'))) as pool:
        if 'train' in sys.argv:gradients(pool)
        if 'dev' in sys.argv:validate(pool)
