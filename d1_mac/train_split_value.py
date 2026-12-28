"""Learn and select two independent, contact-conditioned recovery advantages."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .grip_split_value import SplitValue,HEADS,FEATURES,PERIOD,VERSION,ROOT,inherited,validate
from .split_value_targets import effects,read,GAP
from .train_feedback import measure
from .select_phase import save

SEED=462817
TREES=40
THRESHOLDS=((0.,0.),(.12,.12),(.24,.24),(.36,.36),(.12,.30),(.30,.12))
BALANCED_LIMITS=((0.,0.),(.12,.0),(.24,.0),(.36,.0),(.12,.10),(.24,.10),(.36,.10),(.36,.20))


def samples(trials):
    rows=[s for t in trials for s in t['rows']]
    return np.asarray([s['obs'] for s in rows]),np.asarray([effects(s)[0] for s in rows])


def replay_weights(label,prioritized,balance):
    weights=1.+3.*(abs(label)>=GAP) if prioritized else np.ones(len(label))
    if balance:
        # Equalise total signed target mass, without discarding small effects.
        mass=weights*abs(np.tanh(label/GAP))
        for side in (label>0,label<0):
            if not side.any():raise ValueError('Missing action direction')
            weights[side]*=.5*mass.sum()/mass[side].sum()
    return weights


def forest(x,label,prioritized,seed,balance=False):
    # Each head has its own replay weights, partitions, targets and seeds.
    rng=np.random.default_rng(seed)
    y=np.tanh(label/GAP)
    weights=replay_weights(label,prioritized,balance)
    def node(ids,depth):
        n=len(ids)
        w=weights[ids]
        total=w.sum()
        weighted=w*y[ids]
        avg=weighted.sum()/total
        if depth==7 or n<28:return float(avg)
        # Multiple random offsets per feature. The gain is reduction in
        # weighted squared error; count real states when limiting leaf size.
        js=rng.integers(0,x.shape[1],size=40)
        cuts=x[rng.choice(ids,size=len(js)),js]
        mask=x[ids[:,None],js]<=cuts
        size=mask.sum(0)
        mass=np.einsum('ij,i->j',mask,w)
        gain=np.einsum('ij,i->j',mask,weighted-w*avg)**2
        gain/=np.maximum(mass*(total-mass),1.)
        gain[(size<12)|(n-size<12)]=0.
        j=int(gain.argmax())
        if gain[j]<=1e-12:return float(avg)
        return [int(js[j]),float(cuts[j]),node(ids[mask[:,j]],depth+1),node(ids[~mask[:,j]],depth+1)]
    return [node(rng.choice(len(x),int(.82*len(x)),replace=False),0) for _ in range(TREES)]


def fit(trials,priority):
    x,y=samples(trials)
    return {h:forest(x,y[:,j],priority,SEED+j) for j,h in enumerate(HEADS)}


def make_policy(heads,limits):
    return dict(version=VERSION,features=list(FEATURES),period=PERIOD,base=inherited(),
                heads=heads,threshold=dict(zip(HEADS,limits)))


def init(heads,limits):
    global policies
    policies=[validate(make_policy(heads,t)) for t in limits]


def evaluate(job):
    c,j=job
    r,g=measure(c,SplitValue,value_policy=policies[j])
    return dict(name=c['name'],passed=r['passed'],active=r['active_steps'],edge=r['upward_Ns'],
                rmse=r['speed_rmse_mps'],pitch=r['peak_pitch_deg'],decisions=g.decisions,
                pose=g.pose_changes,drive=g.drive_changes)


def rank(rows):
    # Full-trial safety first; no reward for a short or unfinished trajectory.
    n=sum(r['passed'] for r in rows)
    four=sum(r['passed'] and r['active']==4 for r in rows)
    score=sum(15*(r['active']==4)+2*r['active']-90*r['rmse']-.06*r['edge']-.4*r['pitch']
              for r in rows if r['passed'])
    return dict(passed=n,active4=four,score=score,pose=sum(r['pose'] for r in rows),
                drive=sum(r['drive'] for r in rows),decisions=sum(r['decisions'] for r in rows))


def rebalance(work,heads,training):
    x,y=samples(training+read(work,'counter'))
    return dict(pose=heads['pose'],drive=forest(x,y[:,1],True,SEED+1,balance=True))


def train(work,workers,balanced=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    groups={k:read(work,k) for k in ('archive','extra','near','validation')}
    if balanced:groups['counter']=read(work,'counter')
    def domain(c):return json.dumps(c['domain'],sort_keys=True)
    all_cases=[domain(r['case']) for g in groups.values() for r in g]
    assert len(set(all_cases))==len(all_cases)
    training=groups['archive']+groups['extra']+groups['near']
    heads=fit(training,True)
    limits=THRESHOLDS
    if balanced:
        heads=rebalance(work,heads,training)
        limits=BALANCED_LIMITS
    valid=[t['case'] for t in groups['validation']]
    results=[]
    with ProcessPoolExecutor(workers,initializer=init,initargs=(heads,limits)) as pool:
        for j,t in enumerate(limits):
            rows=list(pool.map(evaluate,[(c,j) for c in valid]))
            stats=rank(rows)
            results.append(dict(threshold=t,stats=stats,rows=rows))
            print(t,stats,flush=True)
    choice=max(range(len(results)),key=lambda i:tuple(results[i]['stats'][k] for k in ('passed','score')))
    d=validate(make_policy(heads,limits[choice]))
    save(ROOT/('balanced_selection.json' if balanced else 'selection.json'),
         dict(seed=SEED,selected=choice,candidates=results))
    save(ROOT/('balanced.json' if balanced else 'policy.json'),d)
    print('Locked',choice,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--balanced',action='store_true')
    a=p.parse_args()
    train(a.work,a.workers,a.balanced)
