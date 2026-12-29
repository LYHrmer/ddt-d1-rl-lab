"""Two independent paired policy searches, with training-only hard sample replay."""
from concurrent.futures import ProcessPoolExecutor
import json,time,math
import numpy as np
from .flux_course import courses
from .flux_policy import ROOT,SIZE,init
from .flux_trial import run,reward

SEEDS=(178236,764519)
ROUNDS=24
BATCH=10


def save(file,data):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/file).write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')


def score(args):
    row,w=args
    r=run(row,w)
    y=abs(r['end']['y'])
    val=reward(row,r)-6*min(y,.6)-20*r['alignment']
    if r['state']=='veto':val-=.6
    gap=min(b['gap'] for b in r['rails'])
    val+=min(.055,gap)*13
    return [val,r['fast'],r['reason'] or r['state'],y,r['end']['joules'],gap]


def pair(args):
    row,w,step=args
    return [score((row,w+sign*step)) for sign in (1,-1)]


def schedule(epoch):
    scales=np.ones(SIZE)
    # Learn disturbance rejection first on long routes. Then train all channels.
    scales[37:]=1.7
    if epoch<8:scales[:37]=0.
    if epoch>=8:scales[37:]=.56
    return scales,(.30 if epoch<8 else .19 if epoch<16 else .105),(.14 if epoch<8 else .087 if epoch<16 else .047)


def draw(rng,epoch,hard):
    if epoch<8:
        batch=rng.choice([i for i in range(96) if i%4==1 or i%12==11],BATCH,replace=False).tolist()
    else:
        batch=[int(rng.integers(24))*4+k for k in (0,1,2,3,2,3,1)]
        batch+=rng.choice(sorted(hard) or list(range(96)),3).tolist()
    return batch,rng.normal(size=(BATCH,SIZE))


def update(epoch,w,z,rewards):
    scales,_,lr=schedule(epoch)
    dr=np.array([math.tanh((a[0]-b[0])*.75) for a,b in rewards])
    grad=(dr[:,None]*z).mean(axis=0)
    active=grad[scales>0]
    return w+lr*scales*grad/max(.07,np.sqrt(np.mean(active**2)))


def main():
    t=time.monotonic()
    training=list(courses('train'))
    dev=list(courses('dev'))
    log=[]
    options=[]
    with ProcessPoolExecutor(8) as pool:
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            w=init()
            hard=set()
            for epoch in range(ROUNDS+1):
                if epoch%6==0:
                    tests=list(pool.map(score,[(s,w) for s in dev]))
                    quality=[sum(r[1] for r in tests),float(np.mean([r[0] for r in tests]))]
                    options.append(dict(seed=seed,epoch=epoch,w=w.tolist(),quality=quality,dev=tests))
                    print('dev',seed,epoch,quality,round(time.monotonic()-t,1),flush=True)
                    save('candidates.json',options)
                if epoch==ROUNDS:break
                batch,z=draw(rng,epoch,hard)
                scales,step,_=schedule(epoch)
                scores=list(pool.map(pair,[(training[i],w,d*scales*step) for i,d in zip(batch,z)]))
                for i,rs in zip(batch,scores):
                    if any(not r[1] for r in rs):hard.add(i)
                w=update(epoch,w,z,scores)
                log.append(dict(seed=seed,epoch=epoch,ids=batch,scores=scores))
                save('training.json',log)
                print('fit',seed,epoch,sum(r[1] for rs in scores for r in rs),round(time.monotonic()-t,1),flush=True)
    best=max([o for o in options if o['epoch']>0],key=lambda o:o['quality'])
    save('actor.json',{k:v for k,v in best.items() if k!='dev'})
    print('selected',best['seed'],best['epoch'],best['quality'],flush=True)


if __name__=='__main__':main()
