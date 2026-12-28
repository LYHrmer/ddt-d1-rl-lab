"""Fit three independently supervised return horizons and calibrate joint action selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .grip_horizon import (Horizon, VERSION, WINDOWS, ROOT, INPUTS, START, LOW, HIGH,
                           PARAMS, GAINS, PERIOD, features, validate, prior_signatures)
from .horizon_samples import cases, SEED, FOCUS, save
from .train_feedback import measure

FIT_SEED = SEED+50


def utility(m,j):
    # Terminal is absorbing: a fall inside the window cannot be rewarded for
    # cutting off further tracking errors or support impulses.
    success = m['state']=='finish'
    failed = m['state'] is not None and not success
    pitch = m['tilt']/.17 + .28*m['rate']/1.8 + (.45+.23*j)*m['peak']/.30
    tracking = m['rmse']/.16 + .36*abs(m['debt'])/(.04+.025*j) + m['reverse']/.025
    reward = -pitch-tracking + .32*m['distance'] - .016*m['edge']
    if failed:
        return -28. - min(10.,pitch+tracking) + m['distance']
    # For a completed branch reward all four active lifts. For intermediate
    # windows only count lifts already observed, never use future steps.
    return reward + (.25 if not success else 1.)*m['active'] + success*(5+2*(m['active']==4))


def returns(r):
    return np.array([[utility(arm[j],j) for arm in r['arms']] for j in range(3)])


def labels(r):
    # Bounded comparative value vs the seven alternative actions at this
    # exact decision. Sign and ranking are meaningful within each horizon.
    v = returns(r)
    scale = np.array([.065,.18,.38])[:,None,None]
    return np.tanh((v[:,:,None]-v[:,None,:])/scale).sum(2)/7.


def changes(r):
    final = [a[-1] for a in r['arms']]
    split = len({m['state']=='finish' for m in final})>1
    lift = len({m['active'] for m in final})>1
    v = returns(r)
    short,long = (z[:,None]-z[None,:] for z in (v[0],v[2]))
    flip = bool(np.any((short*long<0)&(abs(short)>.06)&(abs(long)>.20)))
    return split,lift,flip


def read(work,key):
    d = json.loads((work/(key+'.json')).read_text())
    if (d['weights']!=prior_signatures() or
            [t['case'] for t in d['trials']]!=list(cases(key))):
        raise ValueError('Changed rollouts '+key)
    return d['trials']


def describe(trials):
    points = [r for t in trials for r in t['rows']]
    flags = np.array([changes(r) for r in points])
    return dict(runs=len(trials),points=len(points),branches=8*len(points),
                empty=sum(not t['rows'] for t in trials),
                **dict(zip(('split','lift','flip'),flags.sum(0).tolist())))


def learn(x,y,weight,seed):
    # Use real samples to bound leaf size. Do not make a separate train/test
    # split between actions, horizons, or adjacent points from one trajectory.
    rng = np.random.default_rng(seed)
    def node(ids,depth):
        w = weight[ids]
        mass = w.sum()
        v = w[:,None]*y[ids]
        center = v.sum(0)/mass
        if depth>=7 or len(ids)<7:
            return center.clip(-1,1).tolist()
        j = rng.integers(0,x.shape[1],40)
        cut = x[rng.choice(ids,size=len(j)),j]
        mask = x[ids[:,None],j]<=cut
        count = mask.sum(0)
        left = np.einsum('ij,i->j',mask,w)
        shift = np.einsum('ij,ik->jk',mask,v-w[:,None]*center)
        gain = np.sum(shift**2,axis=1)/np.maximum(1.,left*(mass-left))
        gain[(count<3)|(count>len(ids)-3)] = 0.
        k = int(gain.argmax())
        if gain[k]<1.e-12:
            return center.clip(-1,1).tolist()
        return [int(j[k]),float(cut[k]),node(ids[mask[:,k]],depth+1),
                node(ids[~mask[:,k]],depth+1)]
    return [node(rng.choice(len(x),int(.9*len(x)),replace=False),0) for _ in range(40)]


def fit(train):
    rows = [r for t in train for r in t['rows']]
    x = np.stack([features(r['obs']) for r in rows])
    y = np.stack([labels(r) for r in rows])
    heads = {}
    for j,key in enumerate(WINDOWS):
        # Prioritise states with meaningful action separation using only
        # outcomes that have appeared by this head's horizon.
        weight = np.array([1.+min(2.,float(np.ptp(z))/0.6) for z in y[:,j]])
        for i,r in enumerate(rows):
            if len({a[j]['state'] not in ('finish',None) for a in r['arms']})>1:
                weight[i] *= 2.
        heads[key] = learn(x,y[:,j],weight,FIT_SEED+j)
    return heads


def prepare(heads):
    global HEADS
    HEADS = heads


def rollout(job):
    c,w = job
    m,g = measure(c,Horizon,heads=HEADS,params=w)
    active,ok = m['active_steps'],m['passed']
    counts = np.sum(g.counts,axis=0)
    # Penalize concentration on either single axle. No reward is gained
    # by falling before the high-support or high-error part of a traversal.
    concentration = max(counts[2:])/max(1,counts.sum())
    reward = (155*ok + 5*m['end_x_m']-145*m['speed_rmse_mps']-22*m['p95_mps']
              -.85*m['peak_pitch_deg']-12*concentration**2
              +ok*(8*active+19*(active==4)-.094*m['upward_Ns']))
    return dict(name=c['name'],passed=ok,state=m['state'],active=active,counts=counts.tolist(),
                rmse=m['speed_rmse_mps'],pitch=m['peak_pitch_deg'],edge=m['upward_Ns'],
                reward=float(reward))


def aggregate(rows):
    counts = np.sum([r['counts'] for r in rows],axis=0)
    return dict(passed=sum(r['passed'] for r in rows),
                active4=sum(r['passed'] and r['active']==4 for r in rows),
                rear=float(counts[3]/max(1,counts.sum())),counts=counts.tolist(),
                mean=float(np.mean([r['reward'] for r in rows])),
                rmse=float(np.mean([r['rmse'] for r in rows])))


def compare(pool,items,params):
    stream = pool.map(rollout,[(c,w) for w in params for c in items])
    data = []
    for w in params:
        rows = [next(stream) for _ in items]
        data.append(dict(params=w.tolist(),summary=aggregate(rows),rows=rows))
    return data


def search(pool,train):
    rng = np.random.default_rng(FIT_SEED+9)
    focus = [t['case'] for t in train if t['case']['name'] in FOCUS]
    normal = [t['case'] for t in train if t['case']['batch']=='extra']
    near = [t['case'] for t in train if t['case']['name'].startswith(('near-','around-'))]
    hard = [t['case'] for t in train if t['state']!='finish' and t['case'] not in focus and t['rows']]
    mean,sd = START.copy(),(HIGH-LOW)*.26
    log,winners = [],[]
    for step in range(6):
        jobs = focus.copy()
        for group,n in ((near,2),(hard,2),(normal,3)):
            options = [c for c in group if c not in jobs]
            jobs += [options[i] for i in rng.choice(len(options),n,replace=False)]
        pop = rng.normal(mean,sd,(12,len(mean))).clip(LOW,HIGH)
        pop[0] = mean
        if winners:
            pop[1] = winners[-1]
        batch = compare(pool,jobs,pop)
        def score(r):
            return r['summary']['mean'] + .35*aggregate(r['rows'][:2])['mean']
        order = sorted(range(len(batch)),key=lambda j:score(batch[j]))
        best = batch[order[-1]]
        log.append(batch)
        elite = pop[order[-4:]]
        winners.append(elite[-1])
        mean = .25*mean+.75*elite.mean(0)
        sd = np.maximum(.045*(HIGH-LOW),.40*sd+.60*elite.std(0))
        print('generation',step,best['summary'],[r['state'] for r in best['rows'][:2]],flush=True)
    # Carry forward candidates covering both hard cases, then include the
    # initial selector and the final distribution centre as references.
    def guard(b):
        a,t = b['rows'][:2]
        return (a['passed'] and t['passed'], a['active']>=2 and t['active']==4,
                a['pitch']<24., b['summary']['rear']<.60,
                a['reward']+t['reward']+.25*b['summary']['mean'])
    options = sorted(sum(log,[]),key=guard,reverse=True)
    finalists = [START,mean]
    for b in options:
        w = np.array(b['params'])
        if all(np.linalg.norm((w-q)/(HIGH-LOW))>.15 for q in finalists):
            finalists.append(w)
        if len(finalists)>=7:
            break
    return log,finalists


def package(heads,w):
    return validate(dict(version=VERSION,period=PERIOD,inputs=list(INPUTS),
                    actions=list(map(list,GAINS)),names=list(PARAMS),params=w,
                    base=prior_signatures(),heads=heads))


def rank(d):
    a,b = d['focus']
    s = d['summary']
    # Preserve the two historical traversals and limit aggregate reliance
    # on the rear mode, then evaluate generalisation with a small focus term.
    # The 60% condition is a selection preference, never an action quota.
    return (a['passed'] and b['passed'], s['rear']<.60,
            2*s['passed']+s['mean']+.12*(a['reward']+b['reward']))


def main(work,workers):
    batches = {k:read(work,k) for k in ('history','near','extra')}
    report = {k:describe(t) for k,t in batches.items()}
    print('samples',report,flush=True)
    train = sum(batches.values(),[])
    valid = list(cases('validation'))
    routes = [t['case'] for t in train]+valid+list(cases('blind'))
    if len(routes)!=len({json.dumps(c['domain'],sort_keys=True) for c in routes}):
        raise ValueError('Duplicate physics')
    heads = fit(train)
    save(work/'initial.json',package(heads,START.tolist()))
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(heads,)) as pool:
        log,params = search(pool,train)
        save(work/'search.json',log)
        results = compare(pool,valid,params)
        hard = compare(pool,[t['case'] for t in train[:2]],params)
    for j,r in enumerate(results):
        r['focus'] = hard[j]['rows']
        print(j,r['summary'],[(a['state'],a['active'],round(a['pitch'],2)) for a in r['focus']],flush=True)
    idx = max(range(len(results)),key=lambda j:rank(results[j]))
    d = package(heads,results[idx]['params'])
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/'training.json',dict(sets=report,fit_seed=FIT_SEED,selected=idx,
        neighbours=[t['case'] for t in batches['near']],search=log,validation=results))
    save(ROOT/'policy.json',d)
    print('Locked',idx,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=6)
    args = p.parse_args()
    main(args.work,args.workers)
