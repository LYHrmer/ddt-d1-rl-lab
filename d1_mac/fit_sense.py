"""Distil vertical contact labels. Hold out entire episodes, never adjacent frames."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from .sense_estimator import VERSION,ROOT,WIDTH,decode,metrics,KT,DT
from .sense_cases import save,prior_signatures


def fit(work,epochs):
    torch.set_num_threads(1)
    torch.manual_seed(18391)
    data=np.load(work/'signals.npy')
    meta=json.loads((work/'signals.json').read_text())
    if meta['weights']!=prior_signatures():
        raise ValueError('Delta has changed')
    hold=np.repeat([x['stage']=='calibration' for x in meta['episodes']],
                   [x['count'] for x in meta['episodes']])
    x,y=data[:,:75],data[:,75:79]
    mean=x[~hold].mean(0)
    std=x[~hold].std(0).clip(.0001)
    x=torch.tensor(((x-mean)/std).clip(-16,16),dtype=torch.float32)
    a,b=x[~hold],torch.tensor(y[~hold]/125.,dtype=torch.float32)
    layers=[]
    for i,j in zip(WIDTH,WIDTH[1:]):
        layers.extend([nn.Linear(i,j),nn.SiLU()])
    net=nn.Sequential(*layers[:-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00012)
    for k in range(epochs):
        for idx in torch.randperm(len(a)).split(512):
            target=b[idx]
            loads,logits=net(a[idx]).chunk(2,dim=1)
            loss=nn.functional.smooth_l1_loss(loads,target,beta=.045)
            loss+=.045*nn.functional.binary_cross_entropy_with_logits(logits,(target>18/125.).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        if k%5==0:
            print(k,float(loss.detach()),flush=True)
    with torch.no_grad():
        pred=decode(net(x[hold]).numpy())
    test=y[hold]
    score=dict(all=metrics(test,pred),front=metrics(test[:,:2],pred[:,:2]),
               rear=metrics(test[:,2:],pred[:,2:]),peak=metrics(test[test>300],pred[test>300]))
    ROOT.mkdir(parents=True,exist_ok=True)
    save(ROOT/'estimator.json',dict(version=VERSION,kt=KT.tolist(),dt=DT,mean=mean.tolist(),std=std.tolist(),
           layers=[[l.weight.tolist(),l.bias.tolist()] for l in net if isinstance(l,nn.Linear)]))
    save(ROOT/'fit.json',dict(seed=18391,epochs=epochs,train=len(a),test=len(test),metrics=score,**meta))
    print(score)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--epochs',type=int,default=48)
    a=p.parse_args()
    fit(a.work,a.epochs)
