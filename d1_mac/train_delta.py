"""Freeze the Delta actor using paired training and disjoint development trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .delta_cases import ROOT, SEED, FOCUS, GUARDS, cases, save, prior_signatures
from .delta_samples import STAGES, NEUTRAL
from .fit_delta import load
from .grip_delta import Delta, INITIAL, compile_model, validate
from .blend_samples import ForceAudit
from .axle_cases import measure


def prepare(model):
    global NET
    NET=compile_model(model)


def trial(job):
    c,w=job
    selected=[]
    class Recorder(Delta):
        def choose_motor(self,state):
            result=super().choose_motor(state)
            selected.append(self.delta_action)
            return result
    meter=ForceAudit()
    m,_=measure(c,Recorder,delta_model=dict(NET,actor=w),force_audit=meter)
    return dict(name=c['name'],state=m['state'],passed=m['passed'],active=m['active_steps'],
                pitch=m['peak_pitch_deg'],rmse=m['speed_rmse_mps'],edge=m['upward_Ns'],
                force=meter.j.tolist(),decisions=len(selected),
                applied=sum(a!=NEUTRAL for a in selected))


def summarize(rows):
    ok=[r for r in rows if r['passed']]
    def mean(f,values):
        return float(np.mean([f(r) for r in values])) if values else 0.
    return dict(n=len(rows),passed=len(ok),active4=sum(r['active']==4 for r in ok),
                decisions=sum(r['decisions'] for r in rows),applied=sum(r['applied'] for r in rows),
                rmse=mean(lambda r:r['rmse'],rows),pitch=mean(lambda r:r['pitch'],rows),
                edge=mean(lambda r:r['edge'],ok),rear=mean(lambda r:r['force'][1],ok),
                share=mean(lambda r:r['force'][1]/sum(r['force'][:2]),ok))


def score(s):
    return ((225*s['passed']+72*s['active4'])/s['n']-75*s['rmse']-.35*s['pitch']
            -.14*s['edge']-.08*s['rear']-78*s['share'])


def proposals():
    # Span action bounds as well as more conservative/aggressive risks.
    yield INITIAL
    rng=np.random.default_rng(SEED+80)
    for i in range(15):
        level=[.15,.4,.7,1.][i%4]
        yield tuple(rng.uniform([.12,.008,.002,.002,0.,.42],
                                [1.,.11,.055,.15,.14,1.])*[level,level,level,level,1.,1.])
    # Reserve a third of the search for policies that require substantial
    # evidence before changing the motor commands.
    for risk in (.8,1.4):
        for margin in (.08,.23,.42,.70):
            yield (risk,.085,.04,margin,.025,float(rng.uniform(.5,.95)))


def compare(pool,commands,options):
    stream=iter(pool.map(trial,[(c,w) for w in options for c in commands]))
    out=[]
    for w in options:
        rows=[next(stream) for _ in commands]
        out.append(dict(actor=w,summary=summarize(rows),rows=rows))
    return out


def focus_score(r):
    focus=r['rows'][:len(FOCUS)]
    return (sum(x['passed'] for x in focus),sum(x['passed'] and x['active']==4 for x in focus))


def main(work,workers):
    sig=prior_signatures()
    net=validate(json.loads((work/'fit.json').read_text()))
    stats=json.loads((work/'stats.json').read_text())
    hard=list(cases('hard'))
    if tuple(c['name'] for c in hard[:8])!=FOCUS+GUARDS:
        raise ValueError('Changed training priority')
    screen=hard[:8]+list(cases('near'))[::8]+list(cases('train'))[::18]
    options=list(proposals())
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(net,)) as pool:
        screened=compare(pool,screen,options)
        for i,r in enumerate(screened):
            s=r['summary']
            print('screen',i,focus_score(r),s['passed'],s['active4'],s['applied'],flush=True)
        # Avoid spending all development trials on nearly identical actors.
        order=sorted(range(len(options)),key=lambda i:(focus_score(screened[i]),
                       score(screened[i]['summary'])),reverse=True)
        ids=[order[0],next(i for i in order if i>=16)]
        ids=list(dict.fromkeys(ids))
        for i in order:
            if all(abs(screened[i]['summary']['applied']-screened[k]['summary']['applied'])>=6
                   for k in ids):
                ids.append(i)
            if len(ids)==7:
                break
        ids=(ids+[k for k in order if k not in ids])[:7]
        save(work/'screen.json',screened)
        selected=compare(pool,list(cases('validation')),[options[k] for k in ids])
    def rank(i):
        train=screened[ids[i]]
        return (*focus_score(train),score(selected[i]['summary'])+.09*score(train['summary']))
    for i,r in enumerate(selected):
        r['screen_index']=ids[i]
        r['rank']=rank(i)
        print('development',ids[i],r['summary'],rank(i),flush=True)
    i=max(range(len(ids)),key=rank)
    d=validate(dict(net,actor=selected[i]['actor']))
    if prior_signatures()!=sig:
        raise ValueError('Changed Chain during screening')
    data=load(work,STAGES)
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/'training.json',dict(weights=sig,stats=stats,screen=screened,
                                  development=selected,selected=i,states=data))
    save(ROOT/'policy.json',d)
    print('Locked',ids[i],d['actor'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=7)
    args=p.parse_args()
    main(args.work,args.workers)
