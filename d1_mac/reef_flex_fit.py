"""Learn a conditional action-value difference. No held-out rollouts used."""
import json
import numpy as np
from .arc_fit import fit,torch
from .reef_flex import ROOT,BASE,TIGHT,features,compact_score
from .reef_data import generate
from .select_phase import save


def samples(split):
    if split not in ('train','dev'):
        raise ValueError(split)
    def read(root):
        return [json.loads(l) for l in (root/(split+'.jsonl')).read_text().splitlines()]
    samples=[]
    for g,h,row in zip(read(BASE),read(ROOT),generate(split),strict=True):
        assert g['scene']==h['scene']==row
        k=row['decision']
        b=h['run']
        e=b['events'][k]
        if e['profile'] is None:
            continue
        a=g['runs'][(e['a']-3)*8+e['profile']]
        assert all(a['events'][k][key]==e[key] for key in ('obs','sweep','wall','t','joules'))
        x=features(e['obs'],e['sweep'],e['wall'],e['a']-3,e['profile'])
        dp=int(b['passed'])-int(a['passed'])
        delta=(a['end']['joules']-b['end']['joules'])/400+(a['end']['t']-b['end']['t'])/16 if a['passed'] and b['passed'] else 0.
        samples.append((x,dp,delta))
    return samples


def score(data,decisions):
    return (sum(y*int(d) for (_,y,_),d in zip(data,decisions,strict=True)),
            sum(c*int(d) for (_,_,c),d in zip(data,decisions,strict=True)))


def train():
    torch.set_num_threads(1)
    data=samples('train')
    dev=samples('dev')
    net=dict(amplitude=TIGHT)
    rng=np.random.default_rng(28117)
    net['advantage']=[fit([(data[i][0],2*data[i][1]+float(np.clip(data[i][2],-.65,.65)))
                           for i in rng.choice(len(data),int(.84*len(data)),replace=False)],seed)
                      for seed in range(711,720)]
    options=[(j,s,t) for j in range(len(data[0][0])) for s in (-1,1)
             for t in sorted({-10.,10.,*[x[j]*s for x,_,_ in data]})]
    def rule(rows,p):
        j,s,t=p
        return [x[j]*s>=t for x,_,_ in rows]
    net['fixed']=max(options,key=lambda p:score(data,rule(data,p)))
    net['grid']=len(options)
    preds=[[compact_score(x,net) for x,_,_ in d] for d in (data,dev)]
    def selected(i,p):
        return [mu-p[0]*sd>p[1] for mu,sd in preds[i]]
    candidates=[(r,t) for r in (0.,.3,.6,.9,1.2) for t in (0.,.03,.06,.1,.16)]
    choice=max(candidates,key=lambda p:(score(dev,selected(1,p)),score(data,selected(0,p))))
    net['risk'],net['hurdle']=choice
    for i,d in enumerate((data,dev)):
        for label,flags in [('always',[True]*len(d)),('fixed',rule(d,net['fixed'])),('flex',selected(i,choice))]:
            print(i,label,len(d),sum(flags),score(d,flags))
    print(choice,net['fixed'])
    save(ROOT/'policy.json',net)


if __name__=='__main__':
    train()
