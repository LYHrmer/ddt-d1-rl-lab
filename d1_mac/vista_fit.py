"""Train a pair of option advantage functions from counterfactual episode returns."""
import numpy as np
from .vista_data import read,save,ROOT
from .vista_policy import basis,predict
from .vista_train import initial
from .vista_course import COUNTS

MASKS={'no_space':[12,13,14,15,16,17],'no_reach':[18,19],
       'snapshot':[9,10,11,17,23,24,26,27]}
ABLATIVES=(*MASKS,'short','direct_q')
# Floors prevent millimetre noise or near-constant binary inputs dominating.
FLOORS=[.24,.24,.5,.045,.55,.04,.038,.058,.5,.045,.06,.55,
        .6,.16,.55,.45,.45,.6,.75,.5,.65,.04,.05,.38,1.,.9,.05,4.]


def calibrate(rows):
    z=[]
    for row in rows:
        for t in row['trials']:
            if t['action']!='stop':continue
            b=t['result']['stop']
            if not b or not b['safe'] or b['cause']!='forecast':continue
            x=t['x']
            z.append([*basis(x[0],x[2],x[3],x[4]),b['distance']])
    a=np.array(z)
    test=np.arange(len(a))%5==0
    x,y=a[~test,:-1],a[~test,-1]
    w=np.linalg.solve(x.T@x+np.eye(x.shape[1])*.025,x.T@y)
    err=a[test,:-1]@w-a[test,-1]
    return w,dict(fit=len(x),holdout=len(err),mae=float(abs(err).mean()),
        p95=float(np.quantile(abs(err),.95)),bias=float(err.mean()),
        oldMAE=float(abs(a[test,2]/4.55-a[test,-1]).mean()))


def returns(r,braking,j,short):
    # All values here are *post*-episode scores. Only sensor history goes to
    # the critic. An early stop never earns a clearance or energy bonus on a
    # traversable course. Long returns include subsequent barriers and falls.
    harm=r['state'] in ('collision','fallen','unstopped')
    if braking:
        if short:return 2.*bool(r['stop'] and r['stop']['safe'])-harm
        if not r['ok']:return -3.-2.*harm
        return 3.+2.*min(1.6,r['hold']['minGap'])-.00025*r['energy']
    cleared=r['n']>j
    gap=min(.09,max(0.,r['gap'][j]))
    if short:return 2.*cleared+12.*gap
    return (4.*r['ok']+1.5*(r['n']-j)+1.*cleared+12.*gap-1.35*harm
            -.00045*r['energy']*r['ok']-.35*min(.5,r['cost']))


def bundle(rows,name,w,short,calibrated=False):
    x=[];values=[]
    for row in rows:
        for t in row['trials']:
            if t['action']!=name:continue
            a=t['x'].copy()
            d=float(w@basis(a[0],a[2],a[3],a[4]))
            a[18]+=a[19]-d
            a[19]=d
            x.append(a)
            val=[returns(r,row['stop'],t['j'],short) for r in (row['base'],t['result'])]
            if calibrated and name=='stop':
                # Avoid learning that a premature veto can win simply because
                # the waiting rollout failed three obstacles later. A completed
                # safety stop on a required task is rewarded for acting before
                # the backstop. These labels exist only in offline training.
                if not row['stop']:
                    val[1]-=3.5
                elif t['result']['ok']:
                    val[1]+=1.5
            values.append(val)
    return np.array(x),np.array(values)


def learn(x,values,name,variant,calibrated=False):
    import torch
    from torch import nn
    torch.manual_seed(421900 if name=='stop' else 22591)
    mean=x.mean(0)
    inv=1./np.maximum(x.std(0),FLOORS)
    if calibrated and name=='stop':
        # Limit extrapolation from off-centre recovery states scarcely
        # represented among stop anchors. Keep geometry and reach in metres.
        inv[[0,1,2,3,4,5,8,11,19,20,26,27]]*=.25
    inv[MASKS.get(variant,[])]=0.
    if name=='stop':inv[21:26]=0.
    x0=torch.tensor(np.clip((x-mean)*inv,-4.,4.),dtype=torch.float64)
    d=values[:,1]-values[:,0]
    direct=variant=='direct_q'
    y=torch.tensor(values if direct else d[:,None],dtype=torch.float64)
    # Full-batch Monte Carlo policy improvement. The direct ablation
    # estimates both returns and subtracts only at deployment.
    model=nn.Sequential(nn.Linear(x.shape[1],24),nn.Tanh(),nn.Linear(24,y.shape[1])).double()
    opt=torch.optim.Adam(model.parameters(),lr=.018,weight_decay=.002)
    for _ in range(330 if name=='stop' else 110):
        opt.zero_grad()
        p=model(x0)
        loss=torch.nn.functional.smooth_l1_loss(p,y,beta=.7)
        loss.backward()
        opt.step()
    w,b,out,c=[v.detach().numpy() for v in model.parameters()]
    if direct:out,c=out[1]-out[0],c[1]-c[0]
    else:out,c=out[0],c[0]
    head=[inv,mean,w,b,out,c]
    pred=np.array([predict(head,t) for t in x])
    meaningful=abs(d)>.5
    return [v.tolist() for v in head],dict(n=len(x),mae=float(abs(pred-d).mean()),
        opportunities=int(sum(d>.5)),costly=int(sum(d<-.5)),chosen=int(sum(pred>0.)),
        trainAccuracy=float(np.mean((pred[meaningful]>0)==(d[meaningful]>0))) if meaningful.any() else None)


def fit(calibrated=False):
    import torch
    torch.set_num_threads(1)
    rows=read('pairs')
    assert len(rows)==COUNTS['train']+COUNTS['stop_train']
    w,audit=calibrate(rows)
    results={}
    net=dict(initial(),reach=w.tolist(),heads={})
    for name in ['stop','jump']:
        for variant in ('',*ABLATIVES):
            x,values=bundle(rows,name,w,variant=='short',calibrated)
            key=name+'_'+variant if variant else name
            net['heads'][key],results[key]=learn(x,values,name,variant,calibrated)
            print(key,results[key],flush=True)
    save('refit' if calibrated else 'fit',dict(reach=audit,critics=results))
    save('calibrated' if calibrated else 'learned',net)


if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed study')
    fit()
    fit(True)
