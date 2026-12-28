"""Off-policy matched action returns followed by full-episode CEM calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .conditional_samples import cases, SEED
from .conditional_actions import GAINS, ROOT
from .grip_conditional import (Conditional, VERSION, PARAMS, LOW, HIGH, FEATURES, PERIOD,
                               validate, policy, balanced_signatures, rank_drive, DEFAULT)
from .select_phase import save
from .split_value_targets import scores, read
from .train_feedback import measure

SEED_FIT = SEED + 33


def targets(arms):
    # Return terms measured only after branching. One posture advantage and
    # two *separate* four-action value vectors. Compare actions only within
    # a fixed posture to cancel the difficulty of the state.
    p,d = np.array([scores(a) for a in arms]).T.reshape(2,2,4)
    edge = np.array([a['edge'] for a in arms]).reshape(2,4)
    utility = d+.38*p-.025*edge
    delta = utility[:,:,None] - utility[:,None,:]
    preference = np.tanh(delta/.045).sum(2)/3.
    pose = np.mean(np.tanh((p[1]-p[0])/.10))
    mixed = len({a['failed'] for a in arms})>1
    flip = bool(np.any((delta[0]*delta[1]<0)&(np.abs(delta[0]-delta[1])>=.10)))
    # A single weight per matched snapshot, never upweight just one arm.
    return np.r_[pose, preference.ravel()], (30 if mixed else 5 if flip else
            2 if np.max(np.abs(delta))>=.10 else 1), mixed, flip, utility


def describe(trials):
    rows = [r for t in trials for r in t['rows']]
    labels = [targets(r['arms']) for r in rows]
    return dict(runs=len(trials), points=len(rows), branches=len(rows)*8,
                terminal_splits=sum(t[2] for t in labels),
                reversals=sum(t[3] for t in labels),
                mixed_runs=sum(any(len({a['failed'] for a in s['arms']})>1 for s in t['rows'])
                               for t in trials))


def fit(trials):
    points = [r for t in trials for r in t['rows']]
    x = np.array([r['obs'] for r in points])
    labels = [targets(r['arms']) for r in points]
    y = np.array([z[0] for z in labels])
    w = np.array([z[1] for z in labels],float)
    rng = np.random.default_rng(SEED_FIT)

    def grow(ids,depth):
        mass = w[ids]
        total = mass.sum()
        signed = mass[:,None]*y[ids]
        center = signed.sum(0)/total
        if depth==8 or len(ids)<12:
            return center.clip(-1,1).tolist()
        j = rng.integers(0,x.shape[1],48)
        cuts = x[rng.choice(ids,size=len(j)),j]
        mask = x[ids[:,None],j]<=cuts
        count = mask.sum(0)
        left = np.einsum('ij,i->j',mask,mass)
        shift = np.einsum('ij,ik->jk',mask,signed-mass[:,None]*center)
        gain = np.sum(shift*shift,axis=1)/np.maximum(1.,left*(total-left))
        gain[(count<5)|(count>len(ids)-5)] = 0.
        a = int(gain.argmax())
        if gain[a]<=1e-13:
            return center.clip(-1,1).tolist()
        return [int(j[a]), float(cuts[a]), grow(ids[mask[:,a]],depth+1),
                grow(ids[~mask[:,a]],depth+1)]
    return [grow(rng.choice(len(x),int(.90*len(x)),replace=False),0) for _ in range(36)]


def prepare(forest):
    global TREES
    TREES = forest


def rollout(job):
    c,w = job
    m,g = measure(c,Conditional,params=w,forest=TREES)
    ok = m['passed']
    active = m['active_steps']
    # Only complete passages can earn lower edge support cost.
    reward = (140*ok + 4*m['end_x_m'] - 118*m['speed_rmse_mps'] - 25*m['p95_mps']
              - .38*m['peak_pitch_deg'] + ok*(6*active+15*(active==4)-.075*m['upward_Ns']))
    return dict(name=c['name'],passed=ok,active=active,rmse=m['speed_rmse_mps'],
                pitch=m['peak_pitch_deg'],edge=m['upward_Ns'],state=m['state'],
                reward=reward,decisions=g.counts)


def aggregate(rows):
    common = [r for r in rows if r['passed']]
    counts = np.sum([r['decisions'] for r in rows],axis=0)
    return dict(passed=len(common),active4=sum(r['active']==4 for r in common),
                average=float(np.mean([r['reward'] for r in rows])),
                rmse=float(np.mean([r['rmse'] for r in rows])),
                edge=float(np.mean([r['edge'] for r in common])) if common else None,
                counts=counts.tolist())


def compare(pool,cases_,candidates):
    stream = pool.map(rollout,[(c,w) for w in candidates for c in cases_])
    results = []
    for w in candidates:
        rows = [next(stream) for _ in cases_]
        results.append(dict(weights=w.tolist(),summary=aggregate(rows),rows=rows))
    return results


def search(pool,train):
    rng = np.random.default_rng(SEED_FIT+1)
    old = [t['case'] for t in train if not t['case']['name'].startswith('near-')]
    near = [t['case'] for t in train if t['case']['name'].startswith('near-')]
    hard = [t['case'] for t in train if any(targets(r['arms'])[2] or targets(r['arms'])[3]
                                              for r in t['rows'])]
    groups = []
    mean,sd = DEFAULT.copy(),(HIGH-LOW)*.24
    best = []
    for step in range(7):
        chosen = [old[0] if step%2==0 else near[step]]
        for source,number in ((hard,2),(near,2),(old,4)):
            pool_ = [c for c in source if c not in chosen]
            chosen.extend(pool_[i] for i in rng.choice(len(pool_),number,replace=False))
        pop = rng.normal(mean,sd,(10,len(mean))).clip(LOW,HIGH)
        pop[0] = mean
        if best:
            pop[1] = best[-1]
        batch = compare(pool,chosen,pop)
        groups.append(batch)
        order = np.argsort([r['summary']['average'] for r in batch])
        elite = pop[order[-3:]]
        best.append(elite[-1])
        mean = .25*mean+.75*elite.mean(0)
        sd = np.maximum((HIGH-LOW)*.045,.45*sd+.55*elite.std(0))
        print('CEM',step,batch[int(order[-1])]['summary'],flush=True)
    return groups,[DEFAULT,mean,*best[-3:],np.array([.45,.22,-.04,.75,.08,.06,0.])]


def build(forest,weights):
    return validate(dict(version=VERSION,features=list(FEATURES),period=PERIOD,
                    params=list(PARAMS),weights=weights,actions=list(map(list,GAINS)),
                    base=balanced_signatures(),forest=forest))


def inspect(r,weights,forest):
    p,k,adv,q = policy(r['obs'],weights,forest)
    return dict(**r,selected=[p,k],advantages=list(adv),q=q.tolist(),
                by_pose=[rank_drive(q,j,r['obs'],weights)[0] for j in (0,1)])


def main(work,workers):
    datasets = {s:read(work,s) for s in ('archive','near','extra')}
    train = sum(datasets.values(),[])
    valid = list(cases('validation'))
    for split,t in datasets.items():
        if [r['case'] for r in t]!=list(cases(split)):
            raise ValueError('Changed inputs '+split)
    inputs = [t['case'] for t in train]+valid+list(cases('blind'))
    if len(inputs)!=len({json.dumps(c['domain'],sort_keys=True) for c in inputs}):
        raise ValueError('Overlapping inputs')
    stats = {s:describe(t) for s,t in datasets.items()}
    print(stats,flush=True)
    forest = fit(train)
    cv = next(r for r in train[0]['rows'] if r['tick']==239)
    print('CV64 initial',policy(cv['obs'],DEFAULT,forest),flush=True)
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(forest,)) as pool:
        trace,params = search(pool,train)
        save(work/'search.json',trace)
        focus = list(pool.map(rollout,[(train[0]['case'],w) for w in params]))
        results = compare(pool,valid,params)
    for j,r in enumerate(results):
        # This historical guard is part of development, not a validation point.
        r['cv64'] = focus[j]
        print(j,r['summary'],flush=True)
    # Protect the prior CV64 traversal. Rank eligible candidates by held-out
    # passage count, then break ties with mean full-episode return.
    def rank(j):
        guard = focus[j]
        s = results[j]['summary']
        return guard['passed'] and guard['active']>=2, s['passed'], s['average']
    idx = max(range(len(results)),key=rank)
    weights = results[idx]['weights']
    record = inspect(cv,weights,forest)
    d = build(forest,weights)
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/'training.json', dict(stats=stats,seed=SEED_FIT,cv64=record,search=trace,
        parents=[r['case'] for r in datasets['near']],validation=results,selected=idx))
    save(ROOT/'policy.json',d)
    print('Locked',idx,record['selected'],record['by_pose'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    main(args.work,args.workers)
