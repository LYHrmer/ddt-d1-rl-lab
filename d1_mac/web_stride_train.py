"""Search front preview and load transfer in the WASM deployment.

Start with static preview probes, refine on opposing hard cases by CEM,
then select on staggered and switching-speed tracks. Only prior terrain
seeds are used. The --verify path checks selection without rerunning WASM.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .web_stride import OUT,RELAY,simulate,scene,sha
from .relay_audit import speed_changes

KEYS=('rock','split','rear','load','change','transfer')
SEED=8148108
STD=np.array([.0025,.004,.0018,.0024,.010,.55])


def weight(w):
    return dict(version='D1-stride-web-v1',parameters=dict(zip(KEYS,map(float,w),strict=True)))


def select(measure):
    rng=np.random.default_rng(SEED)
    probes={str(i):weight([x,x,0.,0.,0.,0.]) for i,x in enumerate((0,.004,.005,.006,.007,.008,.009,.010,.011,.012,.014,.016))}
    probes.update({str(12+j):weight([.008,.008,0.,u,0.,0.]) for j,u in enumerate((-.002,-.001,.001,.002))})
    cases=[('cross',48108),('cross',44105),('rocks',46101),('rocks',44108)]
    r=measure('rock',probes,cases)
    order=lambda rows:(sum(x['stable'] for x in rows),sum(x['passed'] for x in rows),
                       sum(3*x['lifted']+x['early']+x['rear_early']-.5*x['yaw_deg'] for x in rows))
    ranked=sorted(probes,key=lambda k:order(r[k]),reverse=True)
    probe=ranked[0]
    center=np.array(list(probes[ranked[0]]['parameters'].values()))
    sig=np.array([.0012,.005,.003,.006,.012,.5])
    elite=[]
    indices=[]
    for j in range(2):
        population=np.clip(center+rng.standard_normal((16,6))*sig,
            [.002,0.,-.01,-.018,-.04,-1.5],[.016,.025,.012,.018,.04,1.5])
        gen={str(i):weight(w) for i,w in enumerate(population)}
        r=measure('pool'+str(j),gen,cases[:2])
        ranking=sorted(gen,key=lambda k:order(r[k]),reverse=True)
        for i in ranking:
            if all(x['stable'] for x in r[i]):
                elite.append(gen[i])
                indices.append([j,int(i)])
        top=population[list(map(int,ranking[:4]))]
        center=.2*center+.8*top.mean(0)
        sig=np.maximum(STD*.2,sig*.45+top.std(0)*.55)
    if not elite:
        raise RuntimeError('No candidate cleared the two cross tracks')
    # Search split preview separately, coupled with the measured axle loads.
    gen={}
    for e in elite[:2]:
        for shift in (.006,.010,.013,.016):
            gen[str(len(gen))]=dict(e,parameters={**e['parameters'],'split':shift})
    checks=[measure('split',gen,[('split',s) for s in (48101,44111,46103)]),
            measure('switch',gen,[('split',48131)],.68,speed_changes(.68))]
    def rank(k):
        rows=[r for t in checks for r in t[k]]
        return (sum(x['stable'] for x in rows),sum(x['passed'] for x in rows),
                sum(x['early']+1.5*x['rear_early']+x['lifted']-.04*x['yaw_deg'] for x in rows))
    ranked=sorted(gen,key=rank,reverse=True)
    # Carry the best split setting from each stable CEM lineage. Changes to
    # its paired-front timing can affect the later half of a compound track.
    finalists={k:gen[k] for k in [next(i for i in ranked if int(i)//4==j)
                                  for j in range(min(2,len(elite)))]}
    cross=measure('guard',finalists,[('cross',s) for s in (48108,44105,44112,46108)])
    def final_rank(k):
        rows=[r for t in checks for r in t[k]]+cross[k]
        return (sum(x['stable'] for x in rows),sum(x['passed'] for x in rows),
                sum(x['lifted'] for x in rows),sum(x['rear_early'] for x in rows),
                sum(x['early'] for x in rows))
    pick=max(finalists,key=final_rank)
    return gen[pick],dict(probe=int(probe),elites=indices[:2],member=int(pick),
                          ranking={k:rank(k) for k in ranked},
                          guard={k:final_rank(k) for k in finalists})

def train(site,out,jobs,cache=None,verify=False):
    batches={}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        def measure(label,options,layouts,v=.6,switches=()):
            routes=[scene('quad_'+k,i) for k,i in layouts]
            if cache is None:
                names=list(options)
                def run(keys):
                    return simulate(site,routes,v,keys,{k:options[k] for k in keys},switches=switches)
                arms=pool.map(run,[names[i::jobs] for i in range(min(jobs,len(names)))])
                result={k:[] for k in names}
                for sub in arms:
                    for row in sub:
                        for k,r in row.items():
                            result[k].append(r)
            else:
                if cache[label]['options']!=options:
                    raise ValueError(('Candidate mismatch',label))
                result=cache[label]['result']
            for k in options:
                for row,route in zip(result[k],routes,strict=True):
                    if (row['seed'],row['name'],row['layout'],row['speed'],row.get('switches',[]))!=(
                         route['seed'],route['id'],route['layout'],v,[list(p) for p in switches]):
                        raise ValueError(('Wrong trial',label,k))
            batches[label]=dict(options=options,result=result)
            print(label,len(options)*len(routes),flush=True)
            return result
        weights,chosen=select(measure)
    encoded=(json.dumps(weights,indent=2,allow_nan=False)+'\n').encode()
    count=sum(len(rows) for b in batches.values() for rows in b['result'].values())
    report=dict(relay_sha256=sha(RELAY),stride_sha256=hashlib.sha256(encoded).hexdigest(),
                seed=SEED,columns=40,physics_hz=500,sample_hz=50,depth_hz=10,
                trials=count,chosen=chosen,batches=batches)
    record=json.dumps(report,allow_nan=False,separators=(',',':'))+'\n'
    if verify:
        if encoded!=(out/'web-policy.json').read_bytes() or json.loads(record)!=json.loads((out/'web-training.json').read_bytes()):
            raise ValueError('Stored Stride and reconstructed weights or selections differ')
    else:
        out.mkdir(exist_ok=True,parents=True)
        (out/'web-policy.json').write_bytes(encoded)
        (out/'web-training.json').write_text(record)
    print('Selected',chosen,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--jobs',type=int,choices=range(1,5),default=4)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    cache=json.loads((a.out/'web-training.json').read_bytes())['batches'] if a.verify else None
    train(a.site,a.out,a.jobs,cache=cache,verify=a.verify)
