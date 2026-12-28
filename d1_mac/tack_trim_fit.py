"""Incremental return at the switch. Choose a controller on development only."""
import json
import numpy as np
from .arc_fit import fit,torch
from .arc_policy import infer
from .tack_trim import ROOT,BASE,CAPS,eligible,observation
from .tack_trim_data import difficult,generate
from .select_phase import save
from .tack_funnel import funnel


def data(part):
    assert part in ('train','dev','funnel')
    out=[]
    rows=difficult() if part=='train' else funnel() if part=='funnel' else generate('dev')
    with (ROOT/(part+'.jsonl')).open() as stream:
        for row,line in zip(rows,stream,strict=True):
            g=json.loads(line)
            runs=g['runs']
            assert row==g['scene']
            if len(runs)==1:
                assert not any('feedback' in e for e in runs[0]['events'])
                continue
            assert len(runs)==4
            ev=[next(e for e in r['events'] if 'feedback' in e) for r in runs]
            assert all(e['trim']==i and all(e[k]==ev[0][k] for k in ('obs','pre','mid','z','k','switch','tail','feedback'))
                       for i,e in enumerate(ev))
            f=observation(ev[0])
            if not eligible(f):
                continue
            delta=[int(r['passed'])-int(runs[0]['passed']) for r in runs]
            cost=[(runs[0]['end']['joules']-r['end']['joules'])/400+(runs[0]['end']['t']-r['end']['t'])/20
                  if r['passed'] and runs[0]['passed'] else 0. for r in runs]
            out.append((f,delta,cost))
    return out


def grade(rows,plans):
    return [sum(r[j][p] for r,p in zip(rows,plans,strict=True)) for j in (1,2)]


def main():
    torch.set_num_threads(1)
    import time
    while not (ROOT/'funnel.jsonl').exists() or len((ROOT/'funnel.jsonl').read_text().splitlines())<32:
        time.sleep(3)
    tr,dv=data('train')+data('funnel'),data('dev')
    print('eligible',len(tr),len(dv))
    for rows in (tr,dv):
        print([grade(rows,[i]*len(rows)) for i in range(4)])
    rng=np.random.default_rng(82634)
    arms=[]
    for j in range(1,4):
        batch=[(x,2*d[j]+float(np.clip(c[j],-.48,.48))) for x,d,c in tr]
        arms.append([fit([batch[i] for i in rng.choice(len(tr),int(.9*len(tr)),replace=False)],seed)
                     for seed in range(492,501)])
    options=[(j,s,t,i) for i in range(1,4) for j in range(len(tr[0][0])) for s in (-1,1)
             for t in sorted({-10.,10.,*[x[j]*s for x,_,_ in tr]})]
    def rule(rows,p):
        j,s,t,i=p
        return [i if s*x[j]>=t else 0 for x,_,_ in rows]
    best=max(options,key=lambda p:grade(tr,rule(tr,p)))
    scores=[[[sum(infer(w,x) for w in net)/len(net) for net in arms] for x,_,_ in rows] for rows in (tr,dv)]
    def plans(i,cut):
        return [int(np.argmax(vals))+1 if max(vals)>cut else 0 for vals in scores[i]]
    choices=[0.,.025,.05,.10,.20,.35,.50,.75,1.,1.25,1.5,10.]
    cut=max(choices,key=lambda c:(grade(dv,plans(1,c)),grade(tr,plans(0,c))))
    net=dict(arms=arms,rule=best,grid=len(options),cut=cut,caps=CAPS)
    for i,rows in enumerate((tr,dv)):
        net[('train','dev')[i]]=dict(n=len(rows),rule=grade(rows,rule(rows,best)),
                                      learned=grade(rows,plans(i,cut)),plans=plans(i,cut))
        print(net[('train','dev')[i]])
    # Promote only a strict development completion improvement.
    net['promote']=net['dev']['learned'][0]>0
    print('cut',cut,'rule',best,'promote',net['promote'])
    save(ROOT/'policy.json',net)


if __name__=='__main__':
    main()
