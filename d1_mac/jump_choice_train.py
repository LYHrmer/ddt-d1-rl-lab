"""Categorical PPO for a one-decision crossing task.

Collect the deterministic option returns once in MuJoCo. This short-horizon
environment can then sample current-policy actions without re-integrating
identical physics. Each sample receives only its own chosen action's return.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

ACTIONS = ('roll','step','jump','detour')
ROOT = Path(__file__).parent/'results/nav_jump_rl'
CENTRE = np.array([.073,.056,1.43,2.38,.56,.5])
SCALE = np.array([.049,.095,1.25,.68,.57,.5])
NOISE = np.array([.0025,.006,.04,.05,.055,0.])


def reward(r):
    # Unsafe requests are rejected before liftoff. Do not give those requests
    # the score of the fallback route they happened to trigger.
    if r['forced']!=r['action']:
        return -8.
    if not r['success']:
        return -10. if r['state']=='collision' else -7.
    effort = dict(roll=0.,step=.28,jump=1.78,detour=0.)[r['action']]
    return 12.-.62*r['seconds']-.11*r['pitch']-.055*r['variation']-r['shock']-effort


def load(files):
    rows = {}
    for path in files:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = int(r['challenge'].removeprefix('leapTrain'))
            slot = rows.setdefault(key,{})
            if r['forced'] in slot or not r['obs']:
                raise ValueError('Missing optical estimate or duplicate trial')
            slot[r['forced']] = r
    if set(rows)!=set(range(72)):
        raise ValueError('Collect all 72 training courses')
    samples = [[rows[i][a] for a in ACTIONS] for i in range(len(rows))]
    for group in samples:
        if not all(r['obs']==group[0]['obs'] for r in group):
            raise ValueError('Option trials did not share the same initial observation')
    return samples


def mm(a,b):
    # Avoid platform-specific BLAS reductions in small policy layers.
    return np.einsum('ij,jk->ik',a,b)


def bias(a):
    return np.column_stack([a,np.ones(len(a))])


def train(groups,seed=131941):
    obs = np.asarray([g[0]['obs'] for g in groups])
    rewards = np.array([[reward(r) for r in g] for g in groups])
    rng = np.random.default_rng(seed)
    params = [rng.normal(0,.36,(7,24)),rng.normal(0,.06,(25,4))]
    moments = [[np.zeros_like(p) for p in params] for _ in range(2)]
    batch,updates,epochs = 512,650,4
    def actor(x):
        h = bias(np.tanh(mm(x,params[0])))
        logits = mm(h,params[1])
        exp = np.exp(logits-logits.max(1,keepdims=True))
        return h,exp/exp.sum(1,keepdims=True)
    base = np.zeros(len(obs))
    history = []
    for i in range(updates):
        indices = rng.integers(len(obs),size=batch)
        # Low profiles make up only 1/8 of the training lane distribution.
        # Start there so common failure modes do not eliminate rolling early.
        k = int(batch*.65*max(0.,1-i/(.62*updates)))
        indices[:k] = rng.choice(np.flatnonzero(obs[:,0]<.03),size=k)
        x = bias((obs[indices]+NOISE*rng.standard_normal((batch,6))-CENTRE)/SCALE)
        _,old = actor(x)
        actions = (rng.random((batch,1))>np.cumsum(old,axis=1)[:,:-1]).sum(1)
        lookup = (np.arange(batch),actions)
        score = rewards[indices,actions]
        adv = score-base[indices]
        adv = (adv-adv.mean())/max(adv.std(),.25)
        counts = np.bincount(indices,minlength=len(base))
        mean = np.bincount(indices,weights=score,minlength=len(base))/np.maximum(1,counts)
        base += .25*(mean-base)*(counts>0)
        for j in range(epochs):
            h,probs = actor(x)
            ratio = probs[lookup]/old[lookup]
            active = np.where(adv>0,ratio<1.20,ratio>.80)
            g = (active*adv*ratio)[:,None]*(np.eye(4)[actions]-probs)
            logp = np.log(np.maximum(1.e-14,probs))
            g -= .018*probs*(logp-(probs*logp).sum(1,keepdims=True))
            # Decay a reverse KL exploration bonus to retain rare actions.
            g += (.003+.05*(1-i/updates))*(.25-probs)
            grad = [mm(x.T,mm(g,params[1][:-1].T)*(1-h[:,:-1]**2)), mm(h.T,g)]
            t = i*epochs+j+1
            for k,p in enumerate(params):
                m,v = moments[0][k],moments[1][k]
                d = grad[k]/batch
                m *= .9
                m += .1*d
                v *= .999
                v += .001*d*d
                p += .012*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1.e-8)
        if i==0 or (i+1)%25==0:
            _,prob = actor(bias((obs-CENTRE)/SCALE))
            choices = prob.argmax(1)
            history.append(dict(update=i+1,sampled=float(score.mean()),
                greedy=float(rewards[np.arange(len(obs)),choices].mean()),
                counts=dict(Counter(ACTIONS[k] for k in choices))))
    weights = dict(centre=CENTRE.tolist(),scale=SCALE.tolist(),
                   hidden=params[0].T.tolist(),out=params[1].T.tolist())
    return weights,dict(seed=seed,updates=updates,epochs=epochs,batch=batch,
        simulations=len(groups)*4,banditSamples=batch*updates,
        actions=ACTIONS,noise=NOISE.tolist(),history=history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('log',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,default=ROOT)
    args = parser.parse_args()
    groups = load(args.log)
    w,report = train(groups)
    def encode(obj):
        return json.dumps(obj,allow_nan=False,separators=(',',':'))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'options.jsonl').write_text(''.join(encode(r)+'\n' for g in groups for r in g))
    (args.out/'choice.js').write_text('export const crossWeights='+encode(w)+';\n')
    (args.out/'choice_training.json').write_text(encode(report)+'\n')
    print(report['history'][0],report['history'][-1])


if __name__=='__main__':
    main()
