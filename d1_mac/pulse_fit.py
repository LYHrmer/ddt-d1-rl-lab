"""Paired parameter-space policy gradients with full physical rollouts."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json,time
import numpy as np
from .pulse_policy import ROOT,SIZE,FEAT,B,initial
from .pulse_trial import run,reward,courses


def pair(args):
    scene,w,step=args
    return [score(scene,w+sign*step) for sign in (1,-1)]


def score(scene,w):
    r=run(scene,w)
    return [reward(scene,r),r['state'],r['fast'],r['end']['joules'],r['peak']]


def eval_one(args):
    return score(*args)


def save(file,data):
    (ROOT/file).write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')


def main():
    start=time.monotonic()
    rng=np.random.default_rng(176021)
    train=list(courses('train',96))
    dev=list(courses('dev',24))
    centre=initial()
    scale=np.ones(SIZE)
    scale[:3]=(.65,.42,.5)
    scale[3:3+B*6]=.55
    scale[-4:]=2.
    # Mirrored rollouts for identical terrain, command, actuator queue and wind.
    history=[]
    candidates=[]
    difficult=set()
    with ProcessPoolExecutor(8) as pool:
        for epoch in range(49):
            if epoch%6==0:
                scores=list(pool.map(eval_one,[(s,centre) for s in dev]))
                quality=[sum(r[2] for r in scores),sum(r[1]=='finish' for r in scores),float(np.mean([r[0] for r in scores]))]
                candidates.append(dict(epoch=epoch,w=centre.tolist(),quality=quality,dev=scores))
                print('dev',epoch,quality,Counter(v[1] for v in scores),round(time.monotonic()-start,1),flush=True)
                save('candidates.json',candidates)
            if epoch==48:break
            # Sample disturbed terrain more often. Replay difficult train starts only.
            batch=list(map(int,rng.choice(len(train),10,replace=False)))
            difficult_ids=sorted(difficult) or list(range(1,len(train),3))
            batch+=list(map(int,rng.choice(difficult_ids,6)))
            noise=rng.normal(size=(len(batch),SIZE))
            radius=.13-.085*epoch/48
            jobs=[(train[i],centre,z*radius*scale) for i,z in zip(batch,noise)]
            trials=list(pool.map(pair,jobs))
            for i,p in zip(batch,trials):
                if any(not r[2] for r in p):difficult.add(i)
            vals=np.array([[a[0],b[0]] for a,b in trials])
            diff=vals[:,0]-vals[:,1]
            # Bounded directional derivative to avoid one early crash dominating.
            gradient=np.tanh(diff/.8)@noise/len(noise)
            centre+=scale*(.055-.034*epoch/48)*gradient/max(.05,np.std(gradient))
            history.append(dict(epoch=epoch,ids=batch,returns=trials))
            save('training.json',history)
            print('train',epoch,round(vals.mean(),2),sum(v[2] for p in trials for v in p),round(time.monotonic()-start,1),flush=True)
    selected=max(candidates[1:],key=lambda x:x['quality'])
    save('policy.json',dict(epoch=selected['epoch'],w=selected['w'],quality=selected['quality']))
    print('selected',selected['epoch'],selected['quality'],flush=True)


if __name__=='__main__':
    main()
