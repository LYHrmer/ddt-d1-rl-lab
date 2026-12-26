"""Reproduce the previous release and record signed command headroom in both axles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .grip_axle import Axle
from .reserve_cases import fresh
from .axle_cases import measure as axle_measure

ROOT=Path(__file__).parent/'results/stair_margin'
SEED=3509211


def history():
    for name in ('archive','blind'):
        rows=json.loads((ROOT.parent/'stair_traction'/(name+'.json')).read_text())['rows']
        for r in rows:
            c={k:v for k,v in r.items() if k not in ('current','previous','mode')}
            if name=='blind':c['batch']='unseen'
            yield dict(c,previous=r['current'])


def independent():
    for c in fresh(SEED):
        yield dict(c,batch='independent')


def measure(c,controller,**kwargs):
    trace=[]
    class Recorder(controller):
        def step(self,body,speed,edges,delta,axle,force):
            out=super().step(body,speed,edges,delta,axle,force)
            if self.braking>=.01 and self.coord_gain>0:
                trace.append([body[0],speed,body[1],body[3]/10.,body[4]/.3,out[2],out[5],
                              self.share,self.distribution,self.hazard,self.coord_gain,*axle,
                              sum(force[:2]),sum(force[2:]),self.braking,self.axle_mode])
            return out
    result,agent=axle_measure(c,Recorder,**kwargs)
    agent.audit_trace=trace
    for name,k in [('front',5),('rear',6)]:
        z=np.array([s[k] for s in trace],float)
        result[name+'_neg_ms']=int(20*(z<=-4.99).sum())
        result[name+'_neg_near_ms']=int(20*(z<=-4.5).sum())
        assert result[name+'_abs_ms']==result[name+'_neg_ms']+result[name+'_cap_ms']
        result[name+'_gap']=float(np.mean(5.-abs(z))) if len(z) else 5.
    return result,agent


def previous(c):
    data,agent=measure(c,Axle)
    for k,v in c.get('previous',{}).items():
        if data[k]!=v:raise ValueError((c['batch'],c['group'],c['index'],k,v,data[k]))
    return dict(c,previous=data),agent.audit_trace


def main():
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for name,cases in [('archive',list(history())),('blind',list(independent()))]:
            order=sorted(range(len(cases)),key=lambda i:cases[i].get('previous',{}).get('passed',True))
            results={}
            for i,(row,trace) in zip(order,pool.map(previous,(cases[i] for i in order)),strict=True):
                results[i]=row
                if name=='archive' and not row['previous']['passed']:
                    np.save(args.work/f'trace-{i}.npy',trace)
                if len(results)%64==0:print(name,len(results),flush=True)
            rows=[results[i] for i in range(len(cases))]
            (args.work/(name+'-previous.json')).write_text(json.dumps(rows,allow_nan=False))
            print(name,len(rows),'done',flush=True)

if __name__=='__main__':main()
