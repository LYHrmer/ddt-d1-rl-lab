"""Closed-loop policy improvement using paired physical rollouts and motor abstention."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import os,time,sys
from .pivot_course import courses
from .pivot_trial import run
from .pivot_data import read,save,ROOT
from .pivot_value import NX,NH,SIZE,unpack
from .pulse_trial import reward

SEED=178170703
BATCH=16
N=32


def initial(rule=False):
    # Initialize both controllers with the coupled feedback from pilot 7.
    rng=np.random.default_rng(7161717)
    w=np.zeros(SIZE)
    a,b,c=unpack(w)
    if not rule:
        a[:]=rng.normal(0,.12,a.shape)
        b[:]=rng.normal(0,.13,b.shape)
    c[0,0]=.64
    c[1,0]=.27
    c[4,0]=-.39
    c[5,0]=-.40
    c[6:8,0]=-.88
    c[8,[7,8]]=[.79,.73]
    c[9,6]=.99
    c[10,[9,10]]=[-.23,-.17]
    return w


def spread(rule):
    v=np.zeros(SIZE)
    a,b,c=unpack(v)
    if rule:
        # Fixed load, leg and spin offsets, two-axis feedback, optical stop rule.
        c[1:8,0]=[.32,.3,.3,.29,.33,.36,.36]
        c[8,[7,8]]=.25
        c[9,6]=.40
        c[10,[9,10]]=.18
    else:
        a[:]=.033;b[:]=.031;c[:]=.021
        c[0,:]=.042
        c[0,0]=.09
        c[0,1:5]=.22
        c[0,[5,6,7,8,16,19,20,21,22,23,25,26,35]]=.09
        c[1,[0,5,15,16,17,18,19,20]]=.135
        c[2:6,0]=.155
        c[2:6,[5,7,8,15,19,20]]=.045
        c[6:8,0]=.24
        c[8,[7,8]]=.20
        c[9,6]=.32
        c[10,[9,10]]=.14
    return v


def make(w,threshold=0.):
    return dict(w=w.tolist(),threshold=threshold,brake=read('braking'))


def score(scene,r):
    n=len(r['rails'])
    gap=min(t['gap'] for t in r['rails'])
    hazard=r['state'] in ('collision','fallen','unstopped')
    missed=bool(r['contacts'] and r['contacts'][0][0]>=len(r['actions']))
    # Total policy return, including the following obstacle. Neither the
    # current nor the next obstacle gets credit for aborting the episode.
    R=reward(scene,r)+6.*r['fast']-3*hazard-3*missed-3*(r['state']=='fallen')
    R+=14.*min(.055,gap)-2.*r['peak']-4.*r['recovery']
    if r['fast']:R-=r['end']['joules']/(100*n)
    # Successful runs have a larger energy bill. Offset the common distance
    # term so that energy is not an incentive to terminate early.
    if r['fast']:R+=10.
    return dict(name=scene['name'],reward=float(R),fast=r['fast'],state=r['state'],reason=r['reason'],
                missed=missed,energy=r['end']['joules'],peak=r['peak'],contacts=r['contacts'],
                gap=gap,usage=r['usage'])


def job(spec):
    row,net,mode,capture=spec
    bank=[]
    def trace(s,a,first):
        if first:bank.append(a)
    r=run(row,net,mode,trace if capture else None)
    result=score(row,r)
    if capture:
        # Only input windows generated on the common reference are used by
        # the intervention classifier. The simulated future is never a feature.
        a=bank[0]
        e=[v for v in a.effects if v['stage']!='brake']
        if e:
            result['prefix']=[e[0]['tick'],e[0]['x']]
            if mode=='hold':
                result['windows']=[dict(x=np.round(v['x'],6).tolist(),stage=v['stage'],tick=v['tick'])
                                   for j,v in enumerate(e) if not j%4 or not j or v['stage']!=e[j-1]['stage']]
    return result


def optimize(kind,pool):
    # Plus, minus and the same reference share the scenario and all exogenous draws.
    rows=list(courses(kind))
    rng=np.random.default_rng(SEED+(kind=='route'))
    paired=kind=='train'
    order=rng.permutation(len(rows)).reshape(-1,BATCH)
    weights={k:initial(k=='rule') if paired else np.array(read('intermediate')[k]['w'])
             for k in ('policy','rule')}
    thresholds={k:0. if paired else read('intermediate')[k]['threshold'] for k in weights}
    base={} if paired else read("intermediate")
    log=[]
    start=time.monotonic()
    dim={k:spread(k=='rule') for k in weights}
    velocity={k:np.zeros(SIZE) for k in weights}
    for epoch,ids in enumerate(order,1):
        scale=(1. if epoch<=len(order)*.6 else .67)*(1. if paired else .55)
        eps={k:rng.normal(size=(BATCH,SIZE)) for k in weights}
        jobs=[]
        for j,i in enumerate(ids):
            for k,w in weights.items():
                for sign in (1.,-1.):
                    z=w+scale*sign*eps[k][j]*dim[k]
                    net=make(z,thresholds[k]) if paired else dict(base[k],w=z.tolist())
                    jobs.append((rows[i],net,'rule' if k=='rule' else 'learn',paired))
            if paired:jobs.append((rows[i],make(weights['policy']),'hold',True))
        results=list(pool.map(job,jobs,chunksize=5 if paired else 4))
        group=5 if paired else 4
        if paired:
            for j in range(BATCH):
                part=results[group*j:group*(j+1)]
                assert all(v.get('prefix')==part[0].get('prefix') for v in part[:2]+part[-1:])
        info={}
        for ix,(key,w) in enumerate(weights.items()):
            pairs=list(zip(results[2*ix::group],results[2*ix+1::group],strict=True))
            advantage=np.tanh([.9*(a['reward']-b['reward']) for a,b in pairs])
            update=np.einsum('i,ij->j',advantage,eps[key])/BATCH
            velocity[key]=.32*velocity[key]+update
            w+=.47*scale*dim[key]*velocity[key]
            info[key]=dict(fast=sum(v['fast'] for pair in pairs for v in pair),
                           different=int(sum(a['fast']!=b['fast'] for a,b in pairs)))
        log.append(dict(epoch=epoch,trials=results,info=info,params={k:v.tolist() for k,v in weights.items()}))
        print(kind,epoch,round(time.monotonic()-start,1),info,flush=True)
        if epoch%4==0 or epoch==len(order):save(kind,log)
    return log


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    with ProcessPoolExecutor(int(os.environ.get('D1_PIVOT_WORKERS','8'))) as pool:
        for kind in sys.argv[1:]:
            if kind in ('train','route'):optimize(kind,pool)
            elif kind=='init':save('init',make(initial()))
            elif kind=='select':
                from .pivot_gate import select
                select(pool)
            elif kind=='cal':
                from .pivot_gate import calibrate
                calibrate(pool)
            else:raise ValueError(kind)
