"""Offline option improvement with paired Monte Carlo returns, including failed prefixes."""
import json
import math
import numpy as np
import torch
from torch import nn
from .arc_world import generate
from .arc_policy import ROOT,drift,features,tail_features
from .select_phase import save


def read(split):
    rows=[json.loads(line) for line in (ROOT/(split+'.jsonl')).read_text().splitlines()]
    assert [g['scene'] for g in rows]==list(generate(split))
    return rows


def fit(batch,seed=7413):
    torch.manual_seed(seed)
    x,y=map(lambda a:torch.tensor(a,dtype=torch.float32),zip(*batch))
    net=nn.Sequential(nn.Linear(x.shape[1],12),nn.Tanh(),nn.Linear(12,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.024,weight_decay=.035)
    for i in range(230):
        loss=(net(x).flatten()-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [[l.weight.tolist(),l.bias.tolist()] for l in net if isinstance(l,nn.Linear)]


def outcome(r):
    if not r['passed']:
        return -1.
    costs=[r['end']['t']/40,r['end']['joules']/3000,r['peak']/10,abs(r['y'])/.09]
    return 1+sum(math.exp(-x*x) for x in costs)/4


def train():
    torch.set_num_threads(1)
    trims=read('trim')
    groups=read('train')+read('chain')
    tight=read('tight')
    approaches=[]
    for g in trims:
        a,b=g['runs']
        if a['approaches']:
            xy=drift(*a['approaches'][0]['state'])
            approaches.append((xy,outcome(b)-outcome(a)))
    threshold=max(np.arange(.25,1.41,.025),key=lambda t:sum(z for x,z in approaches if max(x[:2])>t))
    for variant in ('arc','blind','easy','short'):
        data=[]
        returns=[]
        rules=[]
        links=0
        for g in groups:
            k=int(g['scene']['name'].startswith('chain'))
            if variant=='easy' and (k or g['scene']['kind'] in ('late','thick','blocked')):
                continue
            runs=g['runs']
            if len(runs[0]['events'])<=k:
                continue
            obs=runs[0]['events'][k]['obs']
            score=[]
            for side in (0,1):
                paths=[r for r in runs if r['plan'][1]==3+side]
                e=paths[0]['events'][k]
                gate='tail' in e
                links+=int(gate)
                # Exactly one reward at the intermediate return decision.
                # No hint of collision after the gate in the myopic backup.
                q=1. if gate else -1.
                if gate:
                    assert all(p['events'][k]['tail']==e['tail'] for p in paths)
                    a,b=map(outcome,paths)
                    if variant!='short':
                        q+=.9*max(a,b)
                    if paths[1]['plan'][2]==2:
                        returns.append((tail_features(e['tail']),b-a))
                score.append(q)
                data.append((features(obs,side,variant=='blind'),q))
            rules.append((obs,score))
        if variant!='easy':
            for g in tight:
                a,b=g['runs']
                z=a['events'][0]['tail']
                assert z==b['events'][0]['tail']
                returns.append((tail_features(z),outcome(b)-outcome(a)))
        # Calibrate a fast/slow threshold rule on the same tail examples.
        cutoff=max(np.arange(-1.5,1.51,.05),key=lambda t:sum(y for z,y in returns if z[0]>=t))
        def grade(par):
            margin,far=par
            total=0.
            for obs,y in rules:
                gaps=[min(obs[19+i]+far,obs[20+i]) for i in (0,2)]
                side=int(gaps[1]>gaps[0]) if abs(gaps[0]-gaps[1])>margin else int(obs[4]>=0.)
                total+=y[side]
            return total
        margin,far=max([(m,f) for m in (.05,.15,.25,.4) for f in (0.,.35,.6,1.)],key=grade)
        # Easy excludes the wide offset and late-gate samples.
        subset=[(x,y) for x,y in approaches if variant!='easy' or max(x[:2])<.7]
        net=dict(version='arc-1',threshold=float(threshold),cutoff=float(cutoff),margin=margin,far=far,
                 align=fit(subset),route=fit(data),deadband=.16,slow=fit(returns) if returns else None,
                 samples=dict(align=len(subset),sides=len(data),links=links,return_pairs=len(returns)))
        print(variant,threshold,margin,far,net['samples'],flush=True)
        save(ROOT/(variant+'.json'),net)


if __name__=='__main__':
    train()
