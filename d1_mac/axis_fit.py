"""Paired parameter-space policy gradients using only terminal rollout scores."""
from concurrent.futures import ProcessPoolExecutor
import json,time
import numpy as np
from .axis_policy import SIZE,ROOT
from .axis_course import courses
from .axis_trial import run,reward

SEEDS=(39028,82764)
MODES=('axis','rule','clock')
EPOCHS=12
BATCH=8


def save(file,data):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/file).write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')


def score(job):
    row,w,mode=job
    r=run(row,w,mode)
    gap=min(l['gap'] for l in r['rails'])
    q=reward(row,r)-5*min(abs(r['end']['y']),.5)-12*r['alignment']
    q+=17*min(.06,gap)-r['end']['joules']/(240*len(r['rails']))
    if r['state'] in ('collision','fallen','unstopped'):q-=2
    return [q,r['fast'],r['state'],r['end']['joules'],gap]


def main():
    start=time.monotonic()
    train=list(courses('train'))
    dev=list(courses('dev'))
    log=[]
    options=[]
    with ProcessPoolExecutor(8) as pool:
        for mode in MODES:
            for seed in SEEDS:
                rng=np.random.default_rng(seed)
                w=np.zeros(SIZE)
                mask=np.ones((2,3,8))
                if mode!='axis':mask[:,:,2:]=0.
                if mode=='clock':mask[0,0,2:5]=1.
                for epoch in range(1,EPOCHS+1):
                    # Identical data, disturbance, noise and trial count across arms.
                    ids=[int(rng.integers(8))*12+k for k in (0,1,2,3,8,9,10,11)]
                    z=rng.normal(size=(BATCH,SIZE))*mask.ravel()
                    sigma=.155 if epoch<=6 else .083
                    jobs=[(train[i],w+sign*sigma*d,mode) for i,d in zip(ids,z) for sign in (1,-1)]
                    rs=list(pool.map(score,jobs))
                    delta=np.tanh(np.array([a[0]-b[0] for a,b in zip(rs[::2],rs[1::2])])*.85)
                    grad=delta@z/BATCH
                    norm=max(.045,np.sqrt(np.sum(grad**2)/mask.sum()))
                    w=np.clip(w+(.058 if epoch<=6 else .029)*grad/norm,-1.,1.)
                    log.append(dict(mode=mode,seed=seed,epoch=epoch,ids=ids,scores=rs))
                    save('training.json',log)
                    print(mode,seed,epoch,sum(r[1] for r in rs),round(time.monotonic()-start,1),flush=True)
                    if epoch%4==0:
                        tests=list(pool.map(score,[(row,w,mode) for row in dev]))
                        quality=[sum(r[1] for r in tests),-sum(r[2] in ('collision','fallen','unstopped') for r in tests),
                                 float(np.mean([r[0] for r in tests]))]
                        options.append(dict(mode=mode,seed=seed,epoch=epoch,w=w.tolist(),quality=quality,dev=tests))
                        save('candidates.json',options)
                        print('dev',mode,seed,epoch,quality,flush=True)
            best=max((v for v in options if v['mode']==mode),key=lambda o:o['quality'])
            save(('actor' if mode=='axis' else mode)+'.json',{k:v for k,v in best.items() if k!='dev'})
            print('selected',mode,best['seed'],best['epoch'],best['quality'],flush=True)


if __name__=='__main__':main()
