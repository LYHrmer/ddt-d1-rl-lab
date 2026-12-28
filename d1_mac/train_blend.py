"""Fit traction preferences, then optimise contact-dependent horizon weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from .blend_samples import SEED, FOCUS, ROOT, read, cases, save, prior_signatures, ForceAudit
from .grip_blend import (Blend, START, LOW, HIGH, PARAMS, GATE, INPUTS, FORCE, GAINS, PERIOD,
                         VERSION, prior, estimate, features, WINDOWS, validate, context)
from .train_feedback import measure
from .train_horizon import learn, describe, returns

FIT_SEED=SEED+70
SETS=('hard','near','partial','extra')


def physical(m):
    """Value useful advancement without rewarding early stops or wheel fighting."""
    front,rear,bf,br,opposed=m['impulses']
    if m['state'] not in (None,'finish'):
        return -80.
    # Scale by distance made, not by commanded wheel rotation. Loading the
    # front purely to dilute the rear percentage still has a cost.
    return (14.*m['distance']-12.*m['reverse']-3.*abs(m['debt'])
            -.027*(front+rear)-.055*rear-.017*(bf+br)-.11*opposed)


def targets(r):
    u=np.array([[physical(a[j]) for a in r['arms']] for j in (0,2)])
    diff=u[:,:,None]-u[:,None,:]
    return np.tanh(diff/np.array([.085,.42])[:,None,None]).sum(axis=2)/7.


def train_heads(rows):
    x=np.stack([features(r['obs']) for r in rows])
    y=np.stack([targets(r) for r in rows])
    return {k:learn(x,y[:,i],1.+np.ptp(y[:,i],axis=1),FIT_SEED+i)
            for i,k in enumerate(FORCE)}


def softmax(z):
    a=np.exp(z-z.max(1,keepdims=True))
    return a/a.sum(1,keepdims=True)


def pretrain(rows):
    # Train the gate against counterfactual returns, using only the frozen
    # experts to assign credit. No in-sample predictions of the new heads.
    contexts,values=[],[]
    for r in rows:
        x=features(r['obs'])
        q=np.stack([estimate(prior()['heads'][key],x) for key in WINDOWS])
        contexts.append(context(x,q))
        v=returns(r)[2]
        # The same decision may yield only failures. Do not assign a winner
        # from tiny differences between failed attempts.
        passed=np.array([a[-1]['state']=='finish' for a in r['arms']])
        if not passed.any():
            values.append(np.zeros(3))
            continue
        v=np.where(passed,v+.24*np.array([physical(a[-1]) for a in r['arms']]),-60.)
        adv=np.tanh((v[:,None]-v[None,:])/2.).sum(1)/7.
        values.append(softmax(q/.16)@adv)
    inputs=np.array(contexts)
    gain=np.array(values)
    w=START[:2*len(GATE)].reshape(2,-1).copy()
    for _ in range(160):
        probs=softmax(np.column_stack((inputs@w.T,np.zeros(len(rows)))))
        delta=probs*(gain-(gain*probs).sum(1,keepdims=True))
        w+=1.6*(delta[:,:2].T@inputs/len(rows)-.003*w)
    return np.clip(w.ravel(),-2.,2.)


def package(heads,w,avg):
    return validate(dict(version=VERSION,period=PERIOD,inputs=list(INPUTS),names=list(PARAMS),
                         base=prior_signatures(),gate=list(GATE),actions=list(map(list,GAINS)),
                         heads=heads,average=list(avg),params=list(w)))


def prepare(heads):
    global HEADS
    HEADS=heads


def reward(m,forces):
    ok=m['passed']
    front,rear,bf,br,fight=forces
    return float(206.*ok+4.*m['end_x_m']-90.*m['speed_rmse_mps']
                 -.6*m['peak_pitch_deg']+ok*(8.*m['active_steps']+29.*(m['active_steps']==4)
                 -.12*m['upward_Ns']-.16*rear-.03*(front+bf+br)-.12*fight
                 -28.*rear/max(1.e-6,front+rear)))


def rollout(job):
    c,w=job
    policy=dict(heads=HEADS,params=w,average=(1./3,)*3)
    forces=ForceAudit()
    m,g=measure(c,Blend,policy=policy,force_audit=forces)
    j=forces.j.tolist()
    return dict(name=c['name'],state=m['state'],passed=m['passed'],active=m['active_steps'],
                reward=reward(m,j),pitch=m['peak_pitch_deg'],edge=m['upward_Ns'],
                impulses=j,rmse=m['speed_rmse_mps'],counts=g.counts)


def result(batch):
    ok=[r for r in batch if r['passed']]
    return dict(passed=len(ok),active4=sum(r['active']==4 for r in ok),
                reward=float(np.mean([r['reward'] for r in batch])))


def compare(pool,jobs,pop):
    stream=iter(pool.map(rollout,[(c,w) for w in pop for c in jobs]))
    data=[]
    for w in pop:
        rows=[next(stream) for _ in jobs]
        data.append(dict(params=w.tolist(),summary=result(rows),rows=rows))
    return data


def search(pool,train,initial):
    rng=np.random.default_rng(FIT_SEED+4)
    focus=[t['case'] for t in train if t['case']['name'] in FOCUS]
    groups=[[t['case'] for t in train if t['case']['batch']==key] for key in ('near','extra')]
    groups.append([t['case'] for t in train if t['case']['batch'] not in ('near','extra')
                   and t['case'] not in focus and t['state']!='finish'])
    groups.append([t['case'] for t in train if t['case']['batch'] not in ('near','extra')
                   and t['state']=='finish'])
    mean,sd=initial.copy(),.21*(HIGH-LOW)
    log=[]
    best=None
    for gen in range(6):
        jobs=focus.copy()
        for g,n in zip(groups,(2,2,1,1)):
            jobs.extend(g[i] for i in rng.choice(len(g),n,replace=False))
        pop=rng.normal(mean,sd,(12,len(mean))).clip(LOW,HIGH)
        pop[0]=mean
        if best is not None:
            pop[1]=best
        batch=compare(pool,jobs,pop)
        def score(r):
            return r['summary']['reward']+.35*result(r['rows'][:2])['reward']
        order=sorted(range(len(batch)),key=lambda j:score(batch[j]))
        elite=pop[order[-4:]]
        best=elite[-1]
        log.append(batch)
        mean=.25*mean+.75*elite.mean(0)
        sd=np.maximum(.045*(HIGH-LOW),.4*sd+.6*elite.std(0))
        print('generation',gen,[sum(r['rows'][i]['passed'] for r in batch) for i in range(2)],
              batch[order[-1]]['summary'],flush=True)
    def rank(r):
        a,b=r['rows'][:2]
        return (a['passed'] and b['passed'],a['active']==4 and b['active']==4,
                r['summary']['reward']+.35*(a['reward']+b['reward']))
    # Retain diverse finalists. Every candidate must be evaluated on the
    # same development group, regardless of the generation it came from.
    finalists=[]
    for r in sorted(sum(log,[]),key=rank,reverse=True):
        w=np.array(r['params'])
        if all(np.linalg.norm((w-z)/(HIGH-LOW))>.33 for z in finalists):
            finalists.append(w)
        if len(finalists)==5:
            break
    return log,finalists+[mean,initial]


def rank(r):
    # First require recovery of both reported failures, then prioritise full
    # lifts there. Compare success and physical return on new development cases.
    focus=r['focus']
    s=r['summary']
    return (all(t['passed'] for t in focus),sum(t['passed'] and t['active']==4 for t in focus),
            3.*s['passed']+1.3*s['active4']+s['reward']+.08*result(focus)['reward'])


def main(work,workers):
    batches={k:read(work,k) for k in SETS}
    train=sum(batches.values(),[])
    dev=list(cases('validation'))
    all_inputs=[t['case'] for t in train]+dev+list(cases('blind'))+list(cases('confirm'))
    if len(set(tuple(sorted(c['domain'].items())) for c in all_inputs))!=len(all_inputs):
        raise ValueError('Overlapping dynamics')
    rows=[r for t in train for r in t['rows']]
    heads=train_heads(rows)
    w=START.copy()
    w[:2*len(GATE)]=pretrain(rows)
    info={k:describe(v) for k,v in batches.items()}
    print('training',info,w.tolist(),flush=True)
    save(work/'initial.json',package(heads,w,[1./3]*3))
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(heads,)) as pool:
        log,params=search(pool,train,w)
        save(work/'search.json',log)
        focus=compare(pool,[t['case'] for t in train[:2]],params)
        print('focus',[[z['active'] if z['passed'] else z['state'] for z in r['rows']] for r in focus],flush=True)
        results=compare(pool,dev,params)
    for i,r in enumerate(results):
        r['focus']=focus[i]['rows']
        print('validation',i,r['summary'],rank(r),flush=True)
    best=max(range(len(results)),key=lambda j:rank(results[j]))
    # The mean gate over training inputs is used only for the fixed ablation.
    from .grip_blend import gate
    averaged=[]
    for row in rows:
        x=features(row['obs'])
        q=np.stack([estimate(prior()['heads'][k],x) for k in WINDOWS])
        averaged.append(gate(x,q,params[best]))
    d=package(heads,params[best],np.mean(averaged,axis=0))
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/'training.json',dict(sets=info,seed=FIT_SEED,selected=best,pretrained=w.tolist(),
        search=log,validation=results,focus=train[:2]))
    save(ROOT/'policy.json',d)
    print('Locked',best,d['average'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    main(args.work,args.workers)
