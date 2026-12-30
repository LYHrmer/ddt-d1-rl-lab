"""Parameter-space policy gradients with paired, whole-episode returns."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os,sys,time
import numpy as np
from .kite_course import courses
from .kite_trial import run
from .kite_data import read,save,ROOT
from .span_stop import stopped,sustain
from .vista_select import selection
from .vista_eval import simulate as previous

SEED=273182041
EPOCHS=40
CHECKS=(8,16,24,32,40)
@lru_cache(None)
def base(name):
    return read(name)

def make(theta,source='distilled'):
    return dict(base(source),adjust=theta[:390].reshape(6,65).tolist(),route=theta[390:].reshape(4,10).tolist())

def trial(job):
    scene,theta,stop=job
    plant=[]
    def capture(s,a,first):
        if first:plant.extend([s,a])
    if isinstance(theta,str):r=previous(scene,theta,capture)
    else:r=run(scene,make(theta),trace=capture)
    s,a=plant
    hold=sustain(s,a,r) if stop else {}
    good=stopped(dict(scene=scene,runs={'a':r},holds={'a':hold}),'a',len(scene['sequence'])>1) if stop else r['fast']
    hazard=r['state'] in ('collision','fallen','unstopped') or hold.get('state') in ('moved','collision','fallen')
    gap=min(v['gap'] for v in r['rails'])
    cleared=sum(int(l.get('over',False) and l.get('airAtCentre',False) and l['air']>100 and l['gap']>0. and
                    l['speed'] is not None and l['speed']>=1.8) for l in r['rails'])
    # No policy receives contact, clearance, scene or energy. All rewards enter
    # after termination. The return includes every later obstacle and hold.
    reward=10.*good-6.*hazard-3.*(r['state']=='fallen')+2.8*cleared
    reward+=30*min(.06,gap)-2.*r['peak']-4.*r['recovery']
    energy=r['end']['joules']
    if stop:
        reward+=min(1.5,hold.get('minGap',0.))-.001*energy
        if good and r['reason']=='forecast':reward+=.65
    elif good:reward+=(910.-energy/max(1,len(r['rails'])))/80.
    return dict(name=scene['name'],kind='stop_dev' if stop else 'dev',ok=bool(good),
        state=r['state'],reason=r['reason'],energy=energy,hold=hold,gap=gap,cleared=cleared,
        contacts=r['contacts'],R=float(reward),advance=sum(e.get('lead',0)>0 for e in r['actions']))

def gradients(pool):
    regular=list(courses('train'))
    route=list(courses('route'))
    stop=list(courses('stop_train'))
    rng=np.random.default_rng(SEED)
    # Six absolute readouts on the 64 learned features and four approach
    # outputs. Exploration is temporally coherent but evaluated in feedback.
    scale=np.r_[np.repeat([.004,.005,.012,.004,.005,.012],65),
                np.repeat([.025,.07,.10,.10],10)]
    mean=np.zeros_like(scale)
    velocity=np.zeros_like(mean)
    start=time.monotonic()
    log=[]
    for epoch in range(1,EPOCHS+1):
        # Early rounds emphasize independent landings. Then train increasingly
        # long chains, asymmetric support, impulses, missed frames and stops.
        batch=(route+regular)
        if epoch<=10:batch=[s for s in batch if len(s['sequence'])==1]
        elif epoch>22:batch=[s for s in batch if len(s['sequence'])>=3]
        scenes=[(batch[i],False) for i in rng.choice(len(batch),14,replace=False)]
        scenes.extend((stop[i],True) for i in rng.choice(len(stop),2,replace=False))
        eps=rng.standard_normal((len(scenes),len(mean)))
        noise=.85 if epoch<=22 else .55
        jobs=[(s,scale*(mean+sign*noise*e),brake) for (s,brake),e in zip(scenes,eps) for sign in [1,-1]]
        rows=list(pool.map(trial,jobs))
        diff=np.array([u['R']-v['R'] for u,v in zip(rows[::2],rows[1::2])])
        # Bounded paired advantages guard against one catastrophic branch
        # erasing the signal on the common successful, lower-energy branches.
        advantage=np.tanh(diff/2.)
        grad=eps.T@advantage/len(scenes)
        velocity=.55*velocity+grad
        mean=.995*mean+(.61 if epoch<=22 else .4)*velocity
        for r,(_,_,stop_task) in zip(rows,jobs):r['kind']='stop_train' if stop_task else 'train'
        log.append(dict(epoch=epoch,theta=(scale*mean).tolist(),trials=rows))
        save('training',log)
        print('epoch',epoch,sum(r['ok'] for r in rows),sum(r['advance'] for r in rows),
              round(float(np.mean(abs(diff))),3),round(time.monotonic()-start,1),flush=True)

def validate(pool):
    log=read('training')
    trials={0:np.zeros(430),**{k:np.asarray(log[k-1]['theta']) for k in CHECKS}}
    scores={}
    for k,t in [*trials.items(),('rule','rule'),('direct','direct'),('vista','vista')]:
        jobs=[(s,t,split=='stop_dev') for split in ['dev','stop_dev'] for s in courses(split)]
        rows=list(pool.map(trial,jobs))
        scores[k]=dict(selection(rows),runs=rows)
        print('dev',k,selection(rows),flush=True)
    same=set.intersection(*[{r['name'] for r in scores[k]['runs'] if r['ok'] and r['kind']=='dev'} for k in trials])
    for k in trials:
        j=[r['energy'] for r in scores[k]['runs'] if r['name'] in same]
        scores[k]['commonJ']=float(np.mean(j)) if j else scores[k]['energy']
    best=max(CHECKS,key=lambda k:(scores[k]['score'],scores[k]['brake'],-scores[k]['commonJ']))
    save('dev',scores)
    save('selected',dict(make(trials[best]),epoch=best))
    print('selected',best,flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(int(os.getenv('D1_KITE_WORKERS','8'))) as p:
        if 'train' in sys.argv:gradients(p)
        if 'dev' in sys.argv:validate(p)
