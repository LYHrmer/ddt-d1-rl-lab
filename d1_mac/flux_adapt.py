"""Learn roll and wheel support responses from long-chain returns only."""
from concurrent.futures import ProcessPoolExecutor
import time,json,math
import numpy as np
from .flux_policy import ROOT, SIZE
from .flux_fit import save,score,pair,courses

SEED=714380
COUNT=24
WIDTH=32


def batch(rng,epoch):
    rough=[i for i in range(96) if i%12 in (9,11)]
    varied=[i for i in range(96) if i%4==1 and i not in rough]
    return rng.choice(rough,6,replace=False).tolist()+rng.choice(varied,2,replace=False).tolist()


def perturb(rng):
    return rng.normal(size=(8,WIDTH))


def adjust(weights,z,rows,epoch):
    d=np.array([math.tanh((a[0]-b[0])*.92) for a,b in rows])
    g=(d[:,None]*z).mean(axis=0)
    return weights+(.105-.063*epoch/COUNT)*g/max(.055,np.sqrt(np.mean(g*g)))


def main():
    train=list(courses('train'))
    dev=list(courses('dev'))
    parent=json.loads((ROOT/'actor.json').read_text())
    assert len(parent['w'])==SIZE
    rng=np.random.default_rng(SEED)
    weights=np.zeros(WIDTH)
    log=[]
    candidates=[]
    t=time.monotonic()
    with ProcessPoolExecutor(8) as pool:
        for epoch in range(COUNT+1):
            net=np.r_[parent['w'],weights]
            if epoch%4==0:
                scores=list(pool.map(score,[(row,net) for row in dev]))
                quality=[sum(x[1] for x in scores),float(np.mean([x[0] for x in scores]))]
                if epoch==0:assert quality==parent['quality']
                candidates.append(dict(epoch=epoch,w=weights.tolist(),quality=quality,dev=scores))
                print('dev',epoch,quality,round(time.monotonic()-t,1),flush=True)
            if epoch==COUNT:break
            ids=batch(rng,epoch)
            z=perturb(rng)
            rows=list(pool.map(pair,[(train[i],net,np.r_[np.zeros(SIZE),(.18-.1*epoch/COUNT)*noise])
                                     for i,noise in zip(ids,z)]))
            weights=adjust(weights,z,rows,epoch)
            log.append(dict(ids=ids,scores=rows))
            print('adapt',epoch,sum(r[1] for s in rows for r in s),round(time.monotonic()-t,1),flush=True)
    best=max(candidates,key=lambda r:r['quality'])
    save('adapt.json',dict(parent=parent,log=log,candidates=candidates))
    save('actor.json',dict(parent,w=parent['w']+best['w'],adapt=best['epoch'],quality=best['quality']))
    print('selected',best['epoch'],best['quality'],flush=True)


if __name__=='__main__':main()
