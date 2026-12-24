"""Train the 40-column browser policy on WASM with the archived Traction checkpoints.

Run from the repo root after building the static site. The fixed split-height
probes select a coordination residual before the CEM loop on movable stones.
No independent 481xx layouts are read by this script.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np

from .web_relay import OUT,POLICY,simulate,scene,sha

MAC=POLICY.with_name('policy.json')
SEED=8230
AXLE=('lowFront','lowRear','front','rear','hipF','hipR','push','drive')
PROBES=[
    (0,0,0,0,0,0,0,0),(.07,.07,0,0,0,0,0,0),(.08,0,0,0,0,0,0,0),(.045,.05,-.02,0,0,0,0,0),
    (.065,.04,.025,.01,.08,0,.3,1.),(.08,.07,.04,0,.13,.03,.4,1.),(.07,.07,0,0,-.08,0,.3,1.),
    (.08,.07,.0,0,.08,0,.3,1.),(.04,.04,-.03,-.02,-.08,.1,.5,2.),(.09,.09,.03,.005,.04,.06,.0,0.),
    (.065,.065,.02,.01,.06,.08,.65,1.5),(.06,.055,.01,0,-.07,-.04,.65,1.5)]
STD=np.array([.07,.12,.009,.011,.16,.14,.006,4,.75,4,3,1.8,.36,.001,.018])
LOW=np.array([.12,.08,-.012,-.014,-.2,-.3,-.015,-10,-.75,-5,-4.5,-2.,-1.1,-.006,-.04])
HIGH=np.array([.7,1.1,.033,.033,.55,.5,.015,17,2.8,25,13,7,.66,.006,.065])


def reward(rows):
    scores=np.array([
        1200*r['passed']+500*r['stable']+80*r['early']/r['targets']+10*r['lifted']
        -12*r['yaw_deg']-400*r['max_y_m']-7*r['pitch_deg']-450*r['speed_rmse']
        for r in rows])
    return .67*scores.mean()+.33*scores.min()


def select(measure):
    probes={str(i):dict(version='D1-relay-web-v1',parameters=dict(zip(AXLE,v,strict=True)))
            for i,v in enumerate(PROBES)}
    split=measure('early',probes,[('split',s) for s in (44111,44112,46103)])
    ok={k:v for k,v in probes.items() if all(r['stable'] for r in split[k])}
    cross=measure('cross',ok,[('cross',s) for s in (46109,46110,44111,44112,44108,0)])
    fast=measure('cross0.68',ok,[('cross',43202)],.68)
    slow=measure('split0.52',ok,[('split',43202)],.52)
    # The shared rock failure remains in the score. Use the first probe with
    # maximum simultaneous stability as the starting controller.
    def count(k):
        return sum(r['stable'] for r in split[k]+cross[k]+fast[k]+slow[k])
    pick=max(ok,key=count)
    web=json.loads(POLICY.read_text())['parameters']
    native=json.loads(MAC.read_text())['parameters']
    q0=np.array(list(web.values()))
    q1=np.array([native[k] for k in web])

    def candidate(w):
        return probes[pick]|dict(prior=dict(version='D1-traction-v1',parameters=dict(zip(web,w,strict=True))))

    rng=np.random.default_rng(SEED)
    mu=(q0+q1)*.5
    sig=STD
    winner=q0
    joined=[]
    for j in range(3):
        noise=rng.standard_normal((9,len(q0)))
        population=np.clip(np.vstack((mu,winner,q0 if j else q1,mu+sig*noise)),LOW,HIGH)
        candidates={str(i):candidate(w) for i,w in enumerate(population)}
        trials=measure(f'pool{j}',candidates,[('rocks',k) for k in (44108,46101,46102)])
        order=sorted(range(len(population)),key=lambda i:-reward(trials[str(i)]))
        elite=population[order[:4]]
        winner=elite[0]
        mu=.20*mu+.80*elite.mean(0)
        sig=np.maximum(.23*STD,.48*sig+.52*elite.std(0))
        joined.extend((reward(trials[str(i)]),candidates[str(i)]) for i in order[:3])
    ranked=[o for _,o in sorted(joined,key=lambda record:-record[0])]
    measure('screen',{str(i):o for i,o in enumerate(ranked[:6])},
            [('cross',k) for k in (44108,44112,0)])
    unique=[]
    for option in ranked:
        if option not in unique:
            unique.append(option)
    shortlist={str(i):o for i,o in enumerate(unique[:6])}
    checks=[measure('qslow',shortlist,[('split',43202)],.52),
            measure('qfast',shortlist,[('cross',43202)],.68),
            measure('qsplit',shortlist,[('split',k) for k in (44111,44112,46103,0)]),
            measure('qcross',shortlist,[('cross',k) for k in (44108,44111,44112,46109,46110,0)])]
    finalists={k:o for k,o in shortlist.items() if all(r['stable'] for t in checks for r in t[k])}
    if not finalists:
        raise RuntimeError('No candidate met all twelve handling checks')
    checks.append(measure('remain',finalists,[('rocks',0),('bank',0),('split',46106),('rocks',46102)]))
    def priority(k):
        return tuple(sum(r[m] for t in checks for r in t[k]) for m in ('stable','lifted','early'))
    selected=max(finalists,key=priority)
    return finalists[selected],dict(probe=int(pick),member=int(selected),
                 ranking={k:priority(k) for k in finalists},metrics=['stable','lifted','early'])


def train(site,out,jobs,cache=None,verify=False):
    batches={}
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        def measure(label,options,cases,speed=.60):
            routes=[scene('quad_'+name,k) for name,k in cases]
            names=list(options)
            def run(part):
                return simulate(site,routes,speed,list(part),part)
            if cache is None:
                rows={k:[] for k in names}
                groups=[{k:options[k] for k in names[i::jobs]} for i in range(min(len(names),jobs))]
                for batch in executor.map(run,groups):
                    for case in batch:
                        for k,r in case.items():
                            rows[k].append(r)
            else:
                old=cache[label]
                if old['options']!=options:
                    raise ValueError(('Candidate mismatch',label))
                rows=old['out']
            for k in names:
                for row,route in zip(rows[k],routes,strict=True):
                    if (row['speed'],row['name'],row['seed'],row['layout'])!=(
                            speed,route['id'],route['seed'],route['layout']):
                        raise ValueError(('Wrong observation trace',label,k))
            batches[label]=dict(options=options,out=rows)
            print(label,len(names),len(routes),flush=True)
            return rows
        weights,chosen=select(measure)
    content=(json.dumps(weights,indent=2,allow_nan=False)+'\n').encode()
    report=dict(web_traction_sha256=sha(POLICY),mac_traction_sha256=sha(MAC),
                relay_sha256=hashlib.sha256(content).hexdigest(),seed=SEED,columns=40,
                physics_hz=500,sample_hz=50,depth_hz=10,chosen=chosen,batches=batches)
    encoded=json.dumps(report,allow_nan=False,separators=(',',':'))+'\n'
    if verify:
        if content!=(out/'web-policy.json').read_bytes() or json.loads(encoded)!=json.loads((out/'web-training.json').read_bytes()):
            raise ValueError('Released weights or recorded selection differ')
    else:
        out.mkdir(exist_ok=True,parents=True)
        (out/'web-policy.json').write_bytes(content)
        (out/'web-training.json').write_text(encoded)
    print(chosen)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=3)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--verify',action='store_true',help='Recompute CEM and selection from archived WASM observations')
    args=parser.parse_args()
    cache=json.loads((args.out/'web-training.json').read_bytes())['batches'] if args.verify else None
    train(args.site,args.out,args.jobs,cache,verify=args.verify)
