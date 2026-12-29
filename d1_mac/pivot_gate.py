"""Estimate the expected benefit of an intervention versus maintaining the reference.
No model sees the scenario key. The offline harness changes only one control interval.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time,os,sys
import numpy as np
from .pivot_data import ROOT,read,save
from .pivot_course import courses
from .pivot_trial import run
from .pivot_train import make,job,score,initial,N
from .pivot_value import critic


def paired(spec):
    row,net,which,probe=spec
    item=dict(name=row['name'],anchor=which)
    results=[]
    ref=None
    for action in range(3 if probe else 2):
        actors=[]
        def trace(s,a,first):
            if first:actors.append(a)
        r=run(row,dict(net,force=(which,action)),'branch',trace)
        a=actors[0]
        if not a.prefix:
            assert not action
            return dict(item,state=r['state'],reason=r['reason'],contacts=r['contacts'])
        tick,x,j,anchor,h,adv=a.prefix
        assert tick==anchor
        if not action:
            ref=a.prefix
            item.update(tick=tick,x=x+h,launches=j,adv=adv)
        assert a.prefix==ref
        at=[p for p in a.effects if p.get('anchor')==anchor]
        if not action:assert all(not any(p['u']) for p in at)
        active=sum(any(p['u']) for p in at)
        results.append(dict(score(row,r),n=len(r['actions']),gaps=r['bodyMin'],t=r['end']['t'],
            onset=at[0]['gate'],active=active,steps=len(at),first=at[0]['u']))
    return dict(item,runs=results)


def branch(pool,probe=False):
    if probe:
        from .pivot_eval import check
        check()
        policy=read('actor')
    else:
        assert not (ROOT/'lock.json').exists()
        logs=read('train')
        assert len(logs)==N
        policy=make(np.array(logs[-1]['params']['policy']))
        if (ROOT/'stopping.json').exists():policy['stopping']=read('stopping')
        save('base',policy)
    split='probe' if probe else 'match'
    # Alternate stage independently of the four terrain groups.
    args=[(s,policy,('first','next')[i//4%2],probe) for i,s in enumerate(courses(split))]
    rows=[]
    t=time.time()
    for v in pool.map(paired,args):
        rows.append(v)
        if not len(rows)%16:print(split,len(rows),sum('runs' in r for r in rows),round(time.time()-t),flush=True)
    save(split,rows)
    for k in ('first','next'):
        g=[r for r in rows if 'runs' in r and r['anchor']==k]
        print(k,len(g),[sum(r['fast'] for r in v) for v in zip(*(r['runs'] for r in g))],flush=True)


def advantage(v):
    off,on=v['runs'][:2]
    if off['fast']!=on['fast']:return float(on['fast'])-float(off['fast'])
    if on['fast']:
        # Energy is compared only over two completed routes. Decreasing the
        # safety margin or destabilizing the landing is assigned negative return.
        J=(off['energy']-on['energy'])/20.
        gap=(min(.065,on['gap'])-min(.065,off['gap']))*24.
        attitude=(off['peak']-on['peak'])*3.
        return .32*np.tanh(J+gap+attitude)
    return .4*np.tanh(.28*(on['reward']-off['reward']))


def fit_model(x,target,seed):
    import torch as t
    from torch import nn
    t.set_num_threads(1)
    t.manual_seed(seed)
    rng=np.random.default_rng(seed)
    mu=x.mean(0)
    scale=x.std(0).clip(.08)
    z=t.tensor(((x-mu)/scale).clip(-3,3),dtype=t.float32)
    y=t.tensor(target,dtype=t.float32)
    model=nn.Sequential(nn.Linear(48,20),nn.Tanh(),nn.Linear(20,8),nn.Tanh(),nn.Linear(8,1),nn.Tanh())
    opt=t.optim.AdamW(model.parameters(),lr=.006,weight_decay=.07)
    log=[]
    for epoch in range(36):
        if epoch==23:opt.param_groups[0]['lr']*=.3
        for ids in np.array_split(rng.permutation(len(x)),6):
            opt.zero_grad()
            out=model(z[ids]+.065*t.randn_like(z[ids]))[:,0]
            diff=out-y[ids]
            loss=(diff.square()*(1+.55*y[ids].abs())).mean()
            loss.backward()
            opt.step()
        if epoch%5==0:log.append(float(loss.detach()))
    layers=[[v.detach().numpy().astype(float).round(8).tolist() for v in model[j].parameters()] for j in (0,2,4)]
    return dict(seed=seed,layers=layers,mu=mu.tolist(),scale=scale.tolist(),loss=log)


def fit():
    assert not (ROOT/'lock.json').exists()
    rows=[r for r in read('match') if 'runs' in r]
    x=np.array([r['x'] for r in rows])
    target=np.array(list(map(advantage,rows)))
    # Four disjoint folds by route. Fold predictions, never fits on the
    # same prefix, are used for the reliability diagnostics.
    idx=np.random.default_rng(882211).permutation(len(x))%4
    pred=np.zeros(len(x))
    seeds=[399773,102247,645049,505841,287047]
    for i in range(4):
        use=idx!=i
        models=[fit_model(x[use],target[use],k) for k in seeds[:3]]
        pred[~use]=[critic(models,z) for z in x[~use]]
    scores=[dict(name=r['name'],kind=r['anchor'],fold=int(f),observed=float(y),prediction=float(p))
            for r,f,y,p in zip(rows,idx,target,pred,strict=True)]
    save('crossfit',scores)
    models=[fit_model(x,target,k) for k in seeds]
    print('gate',len(rows),float(np.mean(abs(pred-target))),float(np.mean(abs(target))),
          Counter(np.sign(pred)),flush=True)
    save('critic',models)


def key(trials):
    return [sum(r['fast'] for r in trials),
            -sum(r['state'] in ('collision','fallen','unstopped') for r in trials),
            float(np.mean([r['reward'] for r in trials]))]


def calibrate(pool):
    assert not (ROOT/'lock.json').exists()
    p=read('base')
    p.update(critic=read('critic'),stopping=read('stopping'))
    values=[-.12,-.045,0.,.045]
    args=[(row,dict(p,cut=c),'learn',False) for row in courses('cal') for c in values]
    res=list(pool.map(job,args,chunksize=len(values)))
    candidates=[]
    for i,c in enumerate(values):
        g=res[i::len(values)]
        candidates.append(dict(cut=c,key=key(g),trials=g))
    best=max(candidates,key=lambda v:v['key'])
    print('calibration',[r['key'] for r in candidates],best['cut'],flush=True)
    save('calibration',dict(candidates=candidates,best=candidates.index(best)))
    p.update(cut=best['cut'])
    save('intermediate',dict(policy=p,rule=make(np.array(read('train')[-1]['params']['rule']))))


def select(pool):
    assert not (ROOT/'lock.json').exists()
    start=time.time()
    route=read('route')
    base=read('intermediate')
    nets={}
    for mode,p in base.items():
        nets[mode]=[p]+[dict(p,w=route[i-1]['params'][mode]) for i in (4,8,10)]
    pairs=[(k,i) for k in nets for i in range(4)]
    args=[(r,nets[k][i],'learn' if k=='policy' else 'rule',False) for r in courses('dev') for k,i in pairs]
    data={t:[] for t in pairs}
    for j,v in enumerate(pool.map(job,args,chunksize=8)):
        data[pairs[j%8]].append(v)
        if not (j+1)%64:print('dev',(j+1)//8,round(time.time()-start),flush=True)
    result={}
    for k in nets:
        c=[dict(epoch=epoch,net=nets[k][i],key=key(data[k,i]),trials=data[k,i]) for i,epoch in enumerate((0,4,8,10))]
        best=max(range(4),key=lambda i:c[i]['key'])
        print(k,best,[v['key'] for v in c],flush=True)
        result[k]=dict(best=best,candidates=c)
        save('actor' if k=='policy' else 'rule',c[best]['net'])
    save('selection',result)


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='fit':fit()
        elif cmd in ('match','probe'):
            with ProcessPoolExecutor(int(os.environ.get('D1_PIVOT_WORKERS','8'))) as p:
                branch(p,cmd=='probe')
        else:raise ValueError(cmd)
