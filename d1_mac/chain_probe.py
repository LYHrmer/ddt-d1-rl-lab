"""Can front impulse predictions rank actions at a fixed, unseen state?

Reproduce a prefix from rest, change only one command and return control to
the locked actor. These trials are diagnostics, never part of training.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from .chain_cases import cases, save
from .chain_eval import read
from .chain_samples import rollout
from .grip_chain import Chain, ROOT, N, predict, signatures


def targets():
    # Each adhesion family includes six even and six odd indices. Probe
    # decisions one through four in rotation, regardless of success.
    trials=list(cases('blind'))
    for offset in (0,96):
        for i in range(12):
            yield trials[offset+8*i+i%2],i%4


def branch(args):
    c,index,a=args
    class Trial(Chain):
        probe_count=0
        def choose_motor(self,state):
            chosen=super().choose_motor(state)
            self.probe_count+=1
            if self.probe_count!=index+1:
                return chosen
            self.original=chosen[0]
            q,_,j=predict(self.chain_net,state)
            return a,float(q[a]),float(j[a])
    actor=Trial()
    s=rollout(c,actor)
    r=s['rows'][index]
    return dict(name=c['name'],index=index,selected=actor.original,tick=r['tick'],obs=r['obs'],
                action=a,q=r['value'],predicted=r['predicted'],actual=r['front_target'],
                complete=r['complete'],state=s['state'],active=s['active'],edge=s['edge'])


def summarize(rows):
    complete=[r['branches'] for r in rows if all(t['complete'] for t in r['branches'])]
    y=np.array([[t['actual'] for t in b] for b in complete])
    p=np.array([[t['predicted'] for t in b] for b in complete])
    selected=np.array([b[0]['selected'] for b in complete])
    best=p.argmax(1)
    ids=np.arange(len(complete))
    i,j=np.triu_indices(N,1)
    dy=y[:,i]-y[:,j]
    dp=p[:,i]-p[:,j]
    mask=abs(dy)>.1
    def rmse(z):
        return float(np.sqrt(np.mean(z**2)))
    def center(z):
        return z-z.mean(1,keepdims=True)
    return dict(states=len(complete),pairs=int(mask.sum()),correct=int(np.sum((dy*dp>0)&mask)),
                rmse=rmse(p-y),within=rmse(center(p)-center(y)),null_within=rmse(center(y)),
                neutral=float(y[:,0].mean()),predicted_best=float(y[ids,best].mean()),
                selected=float(y[ids,selected].mean()),oracle=float(y.max(1).mean()),
                different_outcome=sum(len({t['state']=='finish' for t in b})>1 for b in complete))


def main(workers):
    sig=signatures()
    ref={r['name']:r for r in read('blind')}
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        stream=pool.map(branch,[(c,i,a) for c,i in targets() for a in range(N)])
        for c,i in targets():
            b=[next(stream) for _ in range(N)]
            refrow=ref[c['name']]
            action=refrow['choices'][i][2]
            expected=b[action]
            if any(r['name']!=c['name'] or r['index']!=i or r['action']!=k
                   or r['selected']!=action or r['tick']!=expected['tick'] or r['obs']!=expected['obs']
                   for k,r in enumerate(b)):
                raise ValueError('Inconsistent prefix')
            if (expected['state']!=refrow['current']['state']
                    or abs(expected['actual']-refrow['forecasts'][i][2])>1.e-9
                    or abs(expected['edge']-refrow['current']['upward_Ns'])>1.e-9):
                raise ValueError('Original rollout diverged')
            obs=expected.pop('obs')
            for r in b:
                r.pop('obs',None)
            rows.append(dict(name=c['name'],obs=obs,branches=b))
            print(c['name'],i,action,flush=True)
    if sig!=signatures():
        raise ValueError('Policy changed')
    stats=summarize(rows)
    print(json.dumps(stats))
    save(ROOT/'probe.json',dict(weights=sig,rows=rows,summary=stats))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=2)
    main(p.parse_args().workers)
