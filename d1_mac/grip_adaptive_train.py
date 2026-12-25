"""Fit a causal error head, then train and select complete low-grip transfers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from .grip_adaptive import Adaptive, FIELDS, HIGH, LOW, ROOT, VERSION, context, gain
from .grip_load import Predictive, ROOT as PRIOR, features, load as previous
from .grip_load_train import road
from .grip_train import run

TRAIN_SEED = 810541
NEARBY_SEED = 810549
HARD = (274,318)
ANCHORS = (49,74,156,195,261,266)
LEADS = (.62,.735,.80)


def archive():
    groups = json.loads((PRIOR/'evaluation.json').read_text())['results']
    # Index alone is ambiguous because the dynamic groups reuse names.
    rows = [(g,r['index'],r['domain'],r['command']) for g,group in groups.items() for r in group['rows']]
    if len(rows)!=341 or [rows[k][:2] for k in HARD]!=[('speed','newSpeed21'),('patch','patch1')]:
        raise ValueError('Unexpected reference cases')
    return rows


def collect(row):
    """Store causal features at each control tick before shifting the targets."""
    group,index,d,cmd = row
    logs = []

    class Hist(Predictive):
        def step(self,body,speed,edges,delta,axle,force):
            dv = 0. if self.prev_speed is None else speed-self.prev_speed
            out = super().step(body,speed,edges,delta,axle,force)
            logs.append([float(out is not delta),speed,dv,*self.support,sum(force[:2]),sum(force[2:]),
                         *features(body,speed,axle,force,delta,dv),*out])
            return out

    metrics = run((d,cmd,previous(),False),controller=Hist,road=road(d),index=index,audit=True)
    return metrics,np.array(logs)


def inputs(a,j):
    r = a[j]
    return context(r[7:30],r[3:5],a[j-1,5:7]/500 if j else (0.,0.))


def fit(logs):
    """Predict the 20–40 ms load residual and mean absolute axle error in N."""
    x,y,f = [],[],[]
    for _,a in logs:
        for j,r in enumerate(a[:-2]):
            if r[0]:
                x.append(inputs(a,j))
                y.append(a[j+1:j+3,5:7].mean(0))
                f.append(r[3:5])
    x,y,f = map(np.asarray,(x,y,f))

    def solve(y):
        return np.linalg.solve(np.einsum('ij,ik->jk',x,x)+np.eye(x.shape[1])*.5,
                               np.einsum('ij,ik->jk',x,y))

    b = solve(y-f)
    yhat = np.maximum(0,f+np.einsum('ij,jk->ik',x,b))
    return np.c_[b,solve(abs(y-yhat).mean(1)[:,None])],len(x)


def affected(cases,logs,model,lead):
    """Until the first nonzero actuation the old observation stream is exact."""
    selected = []
    for k,((_,_,_,cmd),(_,a)) in enumerate(zip(cases,logs,strict=True)):
        for j,r in enumerate(a):
            if not r[0] or r[1]>=lead*cmd or r[2]>=-.115 or max(r[31],r[34])>=-.25:
                continue
            z = np.asarray(inputs(a,j)) @ model
            if gain(cmd,r[1],r[2],r[30:],max(0.,r[3]+z[0]),max(0.,z[2]),lead)>=.03:
                selected.append(k)
                break
    return selected


def neighbors(cases):
    rng = np.random.default_rng(NEARBY_SEED)
    for idx in HARD:
        _,index,d,c = cases[idx]
        for j in range(5):
            field = 'low' if 'low' in d else 'mu'
            yield ('extra',index+'_'+str(j),dict(d,**{field:d[field]+rng.uniform(-.018,.018)}),
                   c+rng.uniform(-.020,.020))


def trial(job):
    (_,idx,d,c),weights,train = job
    return run((d,c,weights,train),controller=Adaptive,road=road(d),index=idx,audit=True)


def search(pool,cases,model):
    rng = np.random.default_rng(TRAIN_SEED)
    mean = np.array([.04,.2,1.,-.073,.03,1.9,.79])
    sd = (HIGH-LOW)*.25
    hist,elite = [],[]
    for g,anchor in enumerate(ANCHORS):
        pop = elite+[mean]+list(np.clip(rng.normal(mean,sd,(13 if g else 23,7)),LOW,HIGH))
        batch = [cases[k] for k in (*HARD,anchor)]
        jobs = [(c,(x,model,.62,False),True) for x in pop for c in batch]
        r = np.array(list(pool.map(trial,jobs))).reshape(len(pop),-1)
        rank = r.mean(1)+r.min(1)*.4+15*(r>8).sum(1)
        best = np.argsort(-rank)
        elite = [pop[k] for k in best[:2]]
        chosen = np.array([pop[k] for k in best[:5]])
        mean = .2*mean+.8*chosen.mean(0)
        sd = np.maximum(.035*(HIGH-LOW),.4*sd+.6*chosen.std(0))
        hist.append((pop,r,rank))
        print(g,r[best[0]],flush=True)
    return hist


def shortlist(hist):
    candidates = {}
    for pop,batch,rank in hist:
        j = np.argmax(rank)
        candidates[tuple(pop[j])] = batch[j,:2].mean()+.4*batch[j,:2].min()
    return np.array(sorted(candidates,key=candidates.get,reverse=True)[:3])


def score(metrics,base,ids):
    # Failed runs do not obtain a bonus for their short contact windows.
    value = -1000.*sum(not a['passed'] for a in metrics)
    for a,k in zip(metrics,ids):
        b = base[k][0]
        if b['passed'] and a['passed']:
            value += (b['upward_Ns']-a['upward_Ns']+12*(a['active_steps']-b['active_steps'])
                      +40*(b['speed_rmse_mps']-a['speed_rmse_mps'])+2*(b['peak_pitch_deg']-a['peak_pitch_deg']))
    return value


RAMPS = ((60,30),(50,30),(55,30),(60,20),(50,40))


def calibrate(pool,cases,logs,model,hist,results):
    """Tune the uncertainty ramp on challenging development rollouts only."""
    lead,_,ids,_,_ = max(results,key=lambda t:t[-1])
    controls = shortlist(hist)
    perturbations = list(neighbors(cases))
    batch = [perturbations[1],cases[274],cases[285]]
    sweep = []
    for ramp in RAMPS:
        for j,x in enumerate(controls):
            metrics = list(pool.map(trial,[(row,(x,model,lead,ramp),False) for row in batch]))
            sweep.append(dict(candidate=j,ramp_N=ramp,metrics=metrics))
    best,final = choose(lead,sweep,results)
    batch = [cases[k] for k in ids]+perturbations
    metrics = {}
    for j in final:
        jobs = [(row,(controls[j],model,lead,best[j]),False) for row in batch]
        metrics[j] = list(pool.map(trial,jobs))
    return sweep,metrics


def choose(lead,sweep,results):
    def cost(item):
        return (sum(not m['passed'] for m in item['metrics']),sum(m['upward_Ns'] for m in item['metrics']))
    ranked = sorted((score,j) for l,j,_,_,score in results if l==lead)
    final = [j for _,j in ranked[-2:]]
    ramps = {j:min((r for r in sweep if r['candidate']==j),key=cost)['ramp_N'] for j in final}
    return ramps,final


def write(out,model,n,hist,results,sweep,metrics,logs):
    chosen = shortlist(hist)
    best = max(results,key=lambda t:t[-1])
    ramps,final = choose(best[0],sweep,results)
    scores = {j:score(metrics[j],logs,best[2]) for j in final}
    winner = max(scores,key=scores.get)
    controls = chosen[winner]
    policy = dict(version=VERSION,fields=FIELDS,control=controls.tolist(),model=model.tolist(),lead=best[0],
                  ramp_N=ramps[winner])
    training = dict(seed=TRAIN_SEED,nearby_seed=NEARBY_SEED,history_indices=list(HARD),anchors=list(ANCHORS),
                    fit_frames=n,fit_indices=list(range(40)),shortlist=chosen.tolist(),
                    training_episodes=sum(r.size for _,r,_ in hist),
                    selection_episodes=sum(len(r[3]) for r in results),
                    calibration_episodes=sum(len(r['metrics']) for r in sweep)+sum(map(len,metrics.values())),
                    calibration_cases=['newSpeed21_1','newSpeed21','newSpeed32'],
                    calibration=sweep,final_metrics=metrics,final_scores=scores,winner=winner,
                    history=[dict(actions=np.asarray(x).tolist(),reward=r.tolist(),rank=z.tolist()) for x,r,z in hist],
                    selection=[dict(lead=l,candidate=j,history_indices=ids,episodes=len(metrics),
                                    failures=[k for k,r in enumerate(metrics) if not r['passed']],score=value)
                               for l,j,ids,metrics,value in results])
    out.mkdir(parents=True,exist_ok=True)
    for name,obj in [('policy',policy),('training',training)]:
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    start = time.monotonic()
    cases = archive()
    with ProcessPoolExecutor(args.workers) as pool:
        logs = list(pool.map(collect,cases))
        model,n = fit(logs[:40])
        hist = search(pool,cases,model)
        chosen = shortlist(hist)
        results = []
        for lead in LEADS:
            ids = affected(cases,logs,model,lead)
            samples = [cases[k] for k in ids]+list(neighbors(cases))
            for j,x in enumerate(chosen):
                metrics = list(pool.map(trial,[(case,(x,model,lead,False),False) for case in samples]))
                rank = score(metrics,logs,ids)
                results.append((lead,j,ids,metrics,rank))
                print(lead,j,rank,flush=True)
        sweep,metrics = calibrate(pool,cases,logs,model,hist,results)
    write(args.out,model,n,hist,results,sweep,metrics,logs)
    print('elapsed',time.monotonic()-start)


if __name__=='__main__':
    main()
