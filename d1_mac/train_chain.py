"""Select the learned 3-step actor with full-rollout policy search and a separate development set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .chain_cases import SEED, ROOT, FOCUS, cases, save
from .chain_samples import ACTIONS
from .fit_chain import load
from .grip_chain import (Chain, START, LOW, HIGH, validate, compile_model, prior_signatures)
from .train_feedback import measure
from .blend_samples import ForceAudit


def prepare(models):
    global MODELS
    MODELS={name:compile_model(d) for name,d in models.items()}


def reward(m,j):
    ok=m['passed']
    f,r,bf,br,cancel=j
    # No reward for narrowing the wheel-rate command or choosing a mode.
    # Evaluate actual traction only on finishes so that a truncated trial
    # does not earn a better score by omitting the last risers.
    return float(225*ok+6*m['end_x_m']-95*m['speed_rmse_mps']-.65*m['peak_pitch_deg']
                 +ok*(9*m['active_steps']+35*(m['active_steps']==4)-.16*m['upward_Ns']
                      -.19*r-.04*(f+bf+br)-.24*cancel-55*r/max(1.e-6,f+r)))


def trial(job):
    c,source,w=job
    meter=ForceAudit()
    selected=[]
    class Recorder(Chain):
        def choose_motor(self,state):
            z=super().choose_motor(state)
            selected.append(z[0])
            return z
    m,_=measure(c,Recorder,params=dict(MODELS[source],params=w),force_audit=meter)
    j=meter.j.tolist()
    return dict(name=c['name'],passed=m['passed'],state=m['state'],active=m['active_steps'],
                reward=reward(m,j),pitch=m['peak_pitch_deg'],rmse=m['speed_rmse_mps'],
                edge=m['upward_Ns'],force=j,actions=selected)


def summarize(rows):
    ok=[r for r in rows if r['passed']]
    counts=np.bincount([j for r in rows for j in r['actions']],minlength=len(ACTIONS))
    return dict(passed=len(ok),active4=sum(r['active']==4 for r in ok),
                score=float(np.mean([r['reward'] for r in rows])),counts=counts.tolist())


def compare(pool,commands,options):
    stream=iter(pool.map(trial,[(c,src,w) for src,w in options for c in commands]))
    result=[]
    for source,w in options:
        rows=[next(stream) for c in commands]
        result.append(dict(source=source,params=w.tolist(),summary=summarize(rows),rows=rows))
    return result


def priority(batch):
    focus=batch['rows'][:2]
    return (all(r['passed'] for r in focus),sum(r['passed'] and r['active']==4 for r in focus),
            batch['summary']['score']+.30*summarize(focus)['score'])


def search(pool):
    rng=np.random.default_rng(SEED+330)
    hard=list(cases('hard'))
    focus=hard[:2]
    batches=[hard[6:],list(cases('near')),list(cases('partial')),list(cases('train'))]
    mean,sd=START.copy(),(HIGH-LOW)*.25
    log=[]
    for generation in range(6):
        group=focus.copy()
        for bank,n in zip(batches,[1,2,1,2]):
            group.extend(bank[i] for i in rng.choice(len(bank),n,replace=False))
        population=rng.normal(mean,sd,(12,len(mean))).clip(LOW,HIGH)
        population[0]=mean
        if generation:
            population[1]=elite[-1]
        result=compare(pool,group,[('second',w) for w in population])
        order=sorted(range(len(result)),key=lambda i:priority(result[i]))
        elite=population[order[-4:]]
        log.append(result)
        mean=.23*mean+.77*elite.mean(0)
        sd=np.maximum(.05*(HIGH-LOW),.35*sd+.65*elite.std(0))
        print('generation',generation,[sum(r['rows'][i]['passed'] for r in result) for i in range(2)],
              sum(priority(r)[1]==2 for r in result),flush=True)
    candidates=[]
    for result in sorted(sum(log,[]),key=priority,reverse=True):
        w=np.array(result['params'])
        if all(np.linalg.norm((w-z)/(HIGH-LOW))>.26 for _,z in candidates):
            candidates.append(('second',w))
        if len(candidates)==5:
            break
    return log,candidates+[('second',mean),('second',START),('first',START)]


def rank(r):
    s=r['summary']
    h=r['focus']
    # Check both requested failures, then compare generalisation and whole-
    # course physical return. Do not let a single demonstration dominate ties.
    return (all(t['passed'] for t in h[:2]),sum(t['passed'] and t['active']==4 for t in h[:2]),
            4*s['passed']+1.25*s['active4']+s['score']+.09*summarize(h)['score'])


def main(work,workers):
    sig=prior_signatures()
    nets={stage:validate(json.loads((work/(stage+'.json')).read_text())) for stage in ('first','second')}
    stats={stage:json.loads((work/(stage+'-stats.json')).read_text()) for stage in nets}
    training=sum([load(work,k) for k in ('sweep','explore','refresh')],[])
    features=np.array([[r['obs'][15],r['front_target']] for t in training for r in t['rows'] if r['complete']])
    contact=np.minimum((4*features[:,0]).astype(int),3)
    prediction=[float(features[contact==i,1].mean()) for i in range(4)]
    held=[r for t in training if t['plan']==-3 for r in t['rows'] if r['complete']]
    refresh=dict(n=len(held),mae=float(np.mean([abs(m['predicted']-m['front_target']) for m in held])))
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(nets,)) as pool:
        log,options=search(pool)
        save(work/'search.json',log)
        guards=compare(pool,list(cases('hard'))[:6],options)
        print('focus',[[t['active'] if t['passed'] else t['state'] for t in r['rows']]
                       for r in guards],flush=True)
        results=compare(pool,list(cases('validation')),options)
    for i,r in enumerate(results):
        r['focus']=guards[i]['rows']
        s=r['summary']
        print('validation',i,r['source'],s['passed'],s['active4'],rank(r),flush=True)
    index=max(range(len(results)),key=lambda j:rank(results[j]))
    choice=results[index]
    d=validate(dict(nets[choice['source']],params=choice['params']))
    if sig!=prior_signatures():
        raise ValueError('Changed parent policy')
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/'training.json',dict(stats=stats,baseline=prediction,refresh=refresh,search=log,
              validation=results,selected=index,sweep=training[:len(ACTIONS)*2]))
    save(ROOT/'policy.json',d)
    print('Locked',index,choice['source'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    main(a.work,a.workers)
