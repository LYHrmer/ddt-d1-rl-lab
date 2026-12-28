"""Full-episode cross-entropy search with failure-weighted case replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
from .grip_settle import Settle,LOW,HIGH,FIELDS
from .settle_cases import ROOT,archive,GUARDS,audit
from .select_phase import save

SEED=271223


def vicinity(c,rng):
    d=c['domain'].copy()
    d['mu']=max(.34,d['mu']+rng.uniform(-.016,.016))
    if 'low' in d:d['low']+=rng.uniform(-.012,.012)
    return dict(c,domain=d,start=c['start']+rng.uniform(-.012,.012),
                end=c['end']+rng.uniform(-.009,.009),onset_s=c['onset_s']+rng.uniform(-.07,.07),
                duration_s=c['duration_s']+rng.uniform(-.06,.06),name=c['name']+'~')


def quality(r,e):
    # Episodes that end early do not gain a smaller edge impulse bonus.
    def kernel(v,scale):return math.exp(-(v/scale)**2)
    speed=kernel(r['speed_rmse_mps'],.19)
    pose=kernel(r['peak_pitch_deg'],23.)
    active=r['active_steps']
    completion=(125+7*active+19*(active==4)+27*kernel(r['upward_Ns'],150)
                -.15*r['upward_Ns']) if r['passed'] else 0.
    contact=e['total_jump']/max(e['transitions'],1)
    flight=e['unloaded']/max(e['frames'],1)
    stability=kernel(contact,.115)*kernel(flight,.22) if e['transitions'] else 0.
    switching=1.2*e['reentries']+4.*e['rapid']+.035*e['active']
    return (completion+9*r['end_x_m']+18*(speed+pose)+8*stability
            -switching-.012*(r['front_abs_ms']+r['rear_abs_ms']))


def rollout(job):
    c,w=job
    m,a=audit(c,Settle,settle_weights=w)
    return dict(reward=quality(m,a),state=m['state'],passed=m['passed'],active=m['active_steps'],
                rmse=m['speed_rmse_mps'],edge=m['upward_Ns'],reentries=a['reentries'],
                exits=a['exits'],rapid=a['rapid'],jump=a['total_jump'],transitions=a['transitions'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    a.work.mkdir(parents=True,exist_ok=True)
    src=archive()
    hard=[k for k,c in src.items() if c['loss']]
    guards=[k for k,c in src.items() if k not in GUARDS and c['prior']['passed']]
    rng=np.random.default_rng(SEED)
    rng.shuffle(guards)
    priority=np.ones(len(hard))
    mean=(LOW+HIGH)*.5
    mean[:7]=[.14,.065,.105,.23,.28,.0,11.]
    sd=(HIGH-LOW)*.255
    epochs=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for n in range(12):
            # Uniform cyclic coverage + sampled failures + local domain variation.
            mandatory=[(2*n+j)%len(hard) for j in (0,1)]
            prob=.25+priority
            prob[mandatory]=0.
            lottery=rng.choice(len(hard),size=2,replace=False,p=prob/prob.sum()).tolist()
            ids=mandatory+lottery
            cases=[src[hard[i]] for i in ids]
            cases.extend([vicinity(cases[2],rng),src[GUARDS[n%len(GUARDS)]],
                          src[guards[2*n]],src[guards[2*n+1]]])
            pop=np.clip(rng.normal(mean,sd,(12,len(mean))),LOW,HIGH)
            pop[0]=mean
            stream=iter(pool.map(rollout,[(c,w) for w in pop for c in cases]))
            entries=[]
            for w in pop:
                runs=[next(stream) for _ in cases]
                rewards=[r['reward'] for r in runs]
                score=sum(rewards)+.32*sum(rewards[5:])+.35*min(rewards)
                entries.append(dict(score=score,action=w.tolist(),runs=runs))
            entries.sort(key=lambda v:-v['score'])
            for j,i in enumerate(ids):
                miss=np.mean([not row['runs'][j]['passed'] for row in entries])
                priority[i]=.52*priority[i]+.48*miss
            elite=np.array([r['action'] for r in entries[:4]])
            mean=.22*mean+.78*elite.mean(0)
            sd=np.maximum(.055*(HIGH-LOW),.35*sd+.65*elite.std(0))
            epochs.append(dict(names=[c['name'] for c in cases],neighbour=cases[4],
                               priority=priority.tolist(),records=entries))
            save(a.work/'epochs.json',dict(seed=SEED,features=FIELDS,hard=hard,epochs=epochs))
            print(n,epochs[-1]['names'],[sum(int(r['runs'][j]['passed']) for r in entries)
                                         for j in range(len(cases))],flush=True)
    save(ROOT/'training.json',dict(seed=SEED,features=FIELDS,hard=hard,epochs=epochs))


if __name__=='__main__':main()
