"""Train the lateral channel from whole trajectory returns on the train split."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .pulse_fit import courses,save,ROOT,reward,run


def score(row,w):
    r=run(row,w)
    y=abs(r['end']['y'])
    return [reward(row,r)-8*min(y,.5),r['fast'],y,r['state']]


def test(arg):
    return score(*arg)


def pair(arg):
    row,w,noise=arg
    return [score(row,dict(w,balance=w['balance']+sign*noise)) for sign in (1,-1)]


def main():
    base=json.loads((ROOT/'policy.json').read_text())
    w=dict(motor=base['w'],balance=np.zeros(36))
    train=[r for r in courses('train',96) if len(r['sequence'])>1]
    dev=list(courses('dev',24))
    rng=np.random.default_rng(782301)
    scale=np.tile(np.repeat([1.,.24,.24],6),2)
    log=[]
    options=[]
    t=time.monotonic()
    with ProcessPoolExecutor(7) as pool:
        for epoch in range(21):
            if epoch%5==0:
                data=list(pool.map(test,[(r,w) for r in dev]))
                quality=[sum(x[1] for x in data),float(np.mean([x[0] for x in data]))]
                print('balance',epoch,quality,round(time.monotonic()-t,1),flush=True)
                options.append(dict(epoch=epoch,balance=w['balance'].tolist(),quality=quality,dev=data))
            if epoch==20:break
            z=rng.normal(size=(8,36))
            ids=rng.choice(len(train),len(z),replace=False)
            results=list(pool.map(pair,[(train[i],w,d*.086*scale) for i,d in zip(ids,z)]))
            delta=np.array([a[0]-b[0] for a,b in results])
            grad=(np.tanh(delta[:,None]*2)*z).mean(axis=0)
            w['balance']+=scale*(.043-.028*epoch/20)*grad/max(.08,np.std(grad))
            log.append(dict(epoch=epoch,rows=[train[i]['name'] for i in ids],scores=results))
            print('step',epoch,sum(a[1] for r in results for a in r),flush=True)
    best=max(options,key=lambda v:v['quality'])
    save('balance_fit.json',dict(log=log,options=options))
    save('actor.json',dict(motor=w['motor'],balance=best['balance'],epoch=[base['epoch'],best['epoch']]))
    print('selected',best['epoch'],best['quality'],flush=True)


if __name__=='__main__':
    main()
