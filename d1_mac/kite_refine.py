"""Second-stage policy gradient in a whitened basis of observed GRU activations."""
import os,sys,time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np
from .kite_course import courses
from .kite_policy import step
from .kite_trial import run
from .kite_data import read,save,ROOT
from .span_stop import sustain,stopped
from .vista_select import selection

SEED=719650191
K=10
CHECKS=(12,24,36)

def basis():
    from .kite_collect import CACHE
    net=read('distilled')
    w=list(map(np.asarray,net['body']))
    buf=np.load(CACHE/'train.npz')
    z=[]
    for seq in np.split(buf['data'],np.cumsum(buf['lens'])[:-1]):
        h=np.zeros(64)
        for t in seq:
            h,f,y=step(w,t[:22],h)
            z.append([*f,1.])
    z=np.array(z)
    cov=np.einsum('ij,ik->jk',z,z)/len(z)
    val,vec=np.linalg.eigh(cov)
    proj=vec[:,-K:].T/np.sqrt(val[-K:,None])
    # Fixed signs for repeatability across eigensolver implementations.
    proj*=np.sign(proj[np.arange(K),np.argmax(abs(proj),axis=1)])[:,None]
    save('basis',dict(project=proj.tolist(),samples=len(z),spectrum=val.tolist()))

@lru_cache(None)
def anchor():return read('selected'),np.array(read('basis')['project'])

def model(delta):
    net,proj=anchor()
    weights=np.einsum('ij,jk->ik',delta,proj)
    body=net['body'][:6]+deepcopy(net['body'][6:])
    body[6][6]=(np.asarray(body[6][6])+weights[6,:64]).tolist()
    body[7][6]+=weights[6,64]
    return dict(net,body=body,adjust=(np.asarray(net['adjust'])+weights[:6]).tolist())

def rollout(item):
    s,delta,brake=item
    plant=[]
    def capture(r,a,first):
        if first:plant.extend((r,a))
    r=run(s,model(delta),trace=capture)
    hold=sustain(*plant,r) if brake else {}
    ok=stopped(dict(scene=s,runs={'a':r},holds={'a':hold}),'a',len(s['sequence'])>1) if brake else r['fast']
    # Sensor information stops at the policy boundary. Body measurements
    # here are offline rewards. Unreached obstacles earn no clearance.
    score=7.*ok-4.*(r['state']=='collision')-8.*(r['state'] in ('fallen','unstopped'))
    score-=4.*min(1.,r['peak'])+7.*r['recovery']
    for obs,parts in zip(r['rails'],r['bodyMin']):
        if obs['speed'] is None:break
        front=min(parts[::2]);rear=min(parts[1::2])
        score+=float(obs['over'] and obs['airAtCentre'] and obs['air']>100 and obs['speed']>=1.8)
        score+=1.7*np.tanh(min(front,rear)*32)+.6*(np.tanh(front*28)+np.tanh(rear*28))
        score+=min(.5,obs['lift']*2.)
    energy=r['end']['joules']
    if ok and not brake:score+=(900.-energy/len(r['rails']))/52.
    if ok and brake:score+=min(1.,hold['minGap'])
    return dict(name=s['name'],kind='stop_dev' if brake else 'dev',state=r['state'],reason=r['reason'],
                contacts=r['contacts'],ok=bool(ok),energy=energy,hold=hold,R=float(score),gap=r['bodyMin'])

def train(pool):
    scenes=list(courses('route'))+list(courses('train'))
    # Oversample difficult low-speed and wide approaches within the training split.
    singles=[s for s in scenes if len(s['sequence'])==1]
    chains=[s for s in scenes if len(s['sequence'])>1]
    slow=[s for s in singles if s['speed']<2. or s['sequence'][0]['d']>.13]
    stops=list(courses('stop_train'))[2::4]+list(courses('stop_train'))[3::4]
    rng=np.random.default_rng(SEED)
    start=time.monotonic()
    v=mean=np.zeros((7,K))
    scale=np.array([.026,.038,.065,.026,.038,.065,.32])[:,None]/np.sqrt(K)
    log=[]
    for epoch in range(1,37):
        mix=([slow]*6+[singles]*4+[chains] if epoch<=12 else
             [slow]*4+[singles]*2+[chains]*5 if epoch<=24 else [slow]*2+[chains]*9)
        batch=[(a[int(rng.integers(len(a)))],False) for a in mix]+[(stops[int(rng.integers(len(stops)))],True)]
        eps=rng.standard_normal((12,7,K))
        sigma=.8 if epoch<=12 else .6 if epoch<=24 else .38
        jobs=[(s,scale*(mean+sign*sigma*e),b) for (s,b),e in zip(batch,eps) for sign in (1,-1)]
        trials=list(pool.map(rollout,jobs))
        for r,(_,_,brake) in zip(trials,jobs):r['kind']='stop_train' if brake else 'train'
        advantage=np.tanh(np.array([a['R']-b['R'] for a,b in zip(trials[::2],trials[1::2])])/1.3)
        grad=(eps*advantage[:,None,None]).mean(0)
        v=.6*v+grad
        mean=.993*mean+(.53 if epoch<=24 else .26)*v
        log.append(dict(epoch=epoch,trials=trials,delta=(scale*mean).tolist()))
        save('refine',log)
        print(epoch,sum(x['ok'] for x in trials),round(float(abs(advantage).mean()),3),round(time.monotonic()-start,1),flush=True)

def select(pool):
    log=read('refine')
    scores={0:read('dev')[str(read('selected')['epoch'])]}
    deltas={i:np.array(log[i-1]['delta']) for i in CHECKS}
    for i,delta in deltas.items():
        jobs=[(s,delta,k=='stop_dev') for k in ('dev','stop_dev') for s in courses(k)]
        rows=list(pool.map(rollout,jobs))
        scores[i]=dict(selection(rows),runs=rows)
        print('dev',i,selection(rows),flush=True)
    common=set.intersection(*[{r['name'] for r in trial['runs'] if r['kind']=='dev' and r['ok']} for trial in scores.values()])
    for g in scores.values():
        g['commonJ']=float(np.mean([r['energy'] for r in g['runs'] if r['name'] in common])) if common else g['energy']
    k=max(scores,key=lambda i:(scores[i]['score'],scores[i]['brake'],-scores[i]['commonJ']))
    save('refine_dev',scores)
    save('final',dict(model(deltas[k]) if k else read('selected'),refinement=k))
    print('selected refinement',k,flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    if 'basis' in sys.argv:basis()
    with ProcessPoolExecutor(int(os.getenv('D1_KITE_WORKERS','8'))) as pool:
        if 'train' in sys.argv:train(pool)
        if 'dev' in sys.argv:select(pool)
