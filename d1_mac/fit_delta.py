"""Fit an ensemble of paired continuous-action critics and calibrate front uncertainty."""
import argparse
import json
from pathlib import Path
import numpy as np

from .delta_cases import SEED, save, prior_signatures
from .delta_samples import STAGES, jobs
from .delta_sensors import inputs
from .grip_delta import (basis, validate, compile_model, heads, predict, VERSION, PARAMS,
                         FEATURES, INITIAL, BASIS, MEMBERS)


def reward(t):
    ok=t['state']=='finish'
    physical=(.0045*t['edge']+.0035*t['rear']+.0007*t['front']+.003*t['opposed']
              +.13*t['rear']/max(t['rear']+t['front'],1.e-6))
    return (2.7*ok+.10*t['distance']-.5*t['error']-.45*t['peak']-.75*t['reverse']
            +ok*(.18*t['active']+.5*(t['active']==4)-physical))


def load(work,stages=STAGES):
    states=[]
    for k in stages:
        d=json.loads((work/('rollouts-'+k+'.json')).read_text())
        if d['weights']!=prior_signatures() or not d.get('tracks_reindexed'):
            raise ValueError('Stale counterfactuals')
        order=[(c['name'],j,c['prior_forecasts'][j][0]) for c,ids,_ in jobs(work,k) for j in ids]
        for r,meta in zip(d['rows'],order,strict=True):
            if ((r['name'],r['index'],r['tick'])!=meta or len(r['branches'])!=7
                    or r['branches'][0]['action']!=[0.,0.,-1.]):
                raise ValueError('Mismatched reference')
            states.append(r)
    return states


def windows(work):
    d=json.loads((work/'sensors.json').read_text())
    if d['weights']!=prior_signatures():
        raise ValueError('Changed sensor baseline')
    train,cal=[],[]
    for r,(c,flag) in zip(d['rows'],inputs(),strict=True):
        if r['name']!=c['name'] or flag!=r['coast']:
            raise ValueError('Mismatched sensor trace')
        (cal if c['batch']=='calibration' else train).extend(r['rows'])
    return train,cal


def fit(rows,extra,epochs=68):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x=np.array([r['obs'] for r in rows])
    center=x.mean(0)
    scale=x.std(0).clip(.035)
    theta=basis([[t['action'] for t in r['branches']] for r in rows])
    value=np.array([[reward(t) for t in r['branches']] for r in rows])
    paired=(value-value[:,:1]).clip(-3.5,3.5)
    imp=np.array([[t['front_target'] for t in r['branches']] for r in rows],dtype=float)
    names,groups=np.unique([r['name'] for r in rows],return_inverse=True)
    complete=np.isfinite(imp)
    def tensor(z):
        return torch.tensor(z,dtype=torch.float32)
    def norm(a):
        return tensor(np.clip((np.array(a)-center)/scale,-4.,4.))
    tx=norm(x)
    phi,y,mask,j=map(tensor,(theta,paired,complete,np.nan_to_num(imp)/3.))
    add_x,add_a,add_j=zip(*extra)
    ex,ef,ej=norm(add_x),tensor(basis(add_a)),tensor(add_j)/3.
    def nll(mu,raw,target):
        std=nn.functional.softplus(raw)+.04
        err=nn.functional.softplus(mu)-target
        return (.5*(err/std).square()+std.log())+.5*err.square()
    trained=[]
    seeds=[]
    for k in range(MEMBERS):
        seed=SEED+620+k
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=nn.Sequential(nn.Linear(len(FEATURES),48),nn.Tanh(),
                          nn.Linear(48,32),nn.Tanh(),nn.Linear(32,3*BASIS))
        # Bootstrap entire trajectories, keeping each seven-way comparison
        # intact. A small uniform component limits duplication of failures.
        freq=rng.multinomial(len(names),np.full(len(names),1./len(names)))
        weight=tensor(.18+.82*freq[groups])
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.012)
        for epoch in range(epochs):
            for ids in torch.randperm(len(rows)).split(64):
                ph=phi[ids]
                h=net(tx[ids]).reshape(-1,3,BASIS)
                out=h@ph.transpose(1,2)
                q,mu,raw=out.unbind(1)
                q=q-q[:,:1]
                err=q-y[ids]
                # Magnitude and all pairwise differences. Upweight states
                # where the choice materially changes the terminal return.
                pair=(err.unsqueeze(2)-err.unsqueeze(1)).square().mean((1,2))
                critic=(err.square().mean(1)+.36*pair)*(.7+.5*y[ids].abs().amax(1))
                prediction=(nll(mu,raw,j[ids])*mask[ids]).mean(1)
                chosen=torch.randint(len(ex),(128,))
                extra_out=(net(ex[chosen]).reshape(-1,3,BASIS)*ef[chosen,None,:]).sum(2)
                sensor=nll(extra_out[:,1],extra_out[:,2],ej[chosen]).mean()
                loss=((critic+.20*prediction)*weight[ids]).mean()+.27*sensor+.008*h.square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
        trained.append([[layer.weight.detach().tolist(),layer.bias.detach().tolist()]
                        for layer in net if isinstance(layer,nn.Linear)])
        seeds.append(seed)
    d=validate(dict(version=VERSION,base=prior_signatures(),features=list(FEATURES),
                    period=10,params=list(PARAMS),actor=list(INITIAL),networks=trained,
                    center=center.tolist(),scale=scale.tolist(),calibration=1.))
    return d,dict(states=len(rows),episodes=len(names),actions=int(imp.size),full=int(complete.sum()),
                  sensor_windows=len(extra),epochs=epochs,seeds=seeds,
                  changed=sum(len({t['state']=='finish' for t in r['branches']})>1 for r in rows),
                  active_changed=sum(len({t['state']=='finish' and t['active']==4
                                          for t in r['branches']})>1 for r in rows))


def calibrate(d,cal):
    m=compile_model(d)
    residual=[]
    for x,action,y in cal:
        _,_,mu,std=predict(heads(m,x),[action],1.)
        residual.append(abs(y-mu[0])/std[0])
    # Fit the two-sided nominal 90% multiplier exclusively on calibration
    # dynamics. Report empirical coverage on separate from-rest trials.
    factor=float(np.clip(np.quantile(residual,.90)/1.644854,.1,5.))
    d['calibration']=factor
    return dict(windows=len(residual),factor=factor)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    w=p.parse_args().work
    states=load(w)
    aux,cal=windows(w)
    d,stats=fit(states,aux)
    stats['calibration']=calibrate(d,cal)
    print(stats,flush=True)
    save(w/'fit.json',validate(d))
    save(w/'stats.json',stats)
