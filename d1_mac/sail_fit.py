"""Offline paired action values. Same terminal rollouts tune both baselines."""
from itertools import product
import json
import numpy as np
from .sail_policy import ROOT,lanes,select,features,gap
from .sail_data import generate
from .arc_fit import fit,outcome,torch


def groups(split):
    rows=[json.loads(s) for s in (ROOT/(split+'.jsonl')).read_text().splitlines()]
    assert [g['scene'] for g in rows]==list(generate(split))
    for g in rows:
        k=g['scene']['decision']
        runs=g['runs']
        if len(runs[0]['events'])<=k:
            continue
        es=[r['events'][k] for r in runs]
        o,s=es[0]['obs'],es[0]['sweep']
        assert all(e['obs']==o and e['sweep']==s and e['a']==3+i for i,e in enumerate(es))
        yield o,s,runs,es


def train():
    torch.set_num_threads(1)
    batch=list(groups('train'))
    grid=list(product(np.arange(.15,.96,.05),np.arange(.5,2.21,.1),[-1.,0.,1.],[.7,1.2,2.]))
    def grade(par):
        return sum(runs[int(gap(o,s,1,par)>gap(o,s,0,par))]['passed'] for o,s,runs,_ in batch if all(lanes(s)))
    par=max(grid,key=grade)
    heads={}
    for kind in ('short','long'):
        data=[]
        for o,s,runs,es in batch:
            for i in (0,1):
                target=outcome(runs[i]) if kind=='long' else float('tail' in es[i])*2-1
                data.append((features(o,s,i),target))
        heads[kind]=[fit(data,seed) for seed in range(400,407)]
    net=dict(version='sail-1',heads=heads,par=par,grid=len(grid),samples=len(data))
    print(par)
    for split in ('train','dev'):
        rows=list(groups(split))
        print(split,len(rows),'both flanks',sum(all(lanes(s)) for _,s,_,_ in rows),
              'feasible',sum(any(r['passed'] for r in runs) for o,s,runs,_ in rows))
        for arm in ('rule','short','sail'):
            print(arm,sum(runs[select(o,s,net,arm)-3]['passed'] for o,s,runs,_ in rows if all(lanes(s))))
    (ROOT/'policy.json').write_text(json.dumps(net,separators=(',',':'))+'\n')


if __name__=='__main__':
    train()
