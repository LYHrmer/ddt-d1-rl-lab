"""Policy search with same-prefix values, fresh ramps and hard-case replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
from .grip_effect import Effect,LOW,HIGH,FIELDS
from .reserve_cases import fresh
from .effect_cases import ROOT,archive,GUARDS,audit
from .select_phase import save

SEED=347801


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
    completion=(175+6*active+19*(active==4)+25*kernel(r['upward_Ns'],150)
                -.158*r['upward_Ns']) if r['passed'] else 0.
    # Require actual motion and stable delivery of the commanded speed.
    switches=1.2*e['reentries']+3.*e['rapid']+.02*e['active']
    return (completion+9*r['end_x_m']+58*speed+15*pose-90*r['speed_rmse_mps']
            -25*(r['p95_mps'] or 1.)-switches-.015*(r['front_abs_ms']+r['rear_abs_ms']))


def rollout(job):
    c,w=job
    m,a=audit(c,Effect,effect_weights=w)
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
    mean=np.array([.50,.58,-.23,.18,0.,-.20,.43,.26,.13,0.,0.,0.,0.,0.,-.02,.16,-.03,-.03,.65,-.02])
    sd=(HIGH-LOW)*.18
    ramps=list(fresh(SEED+100,n=6))
    for c in ramps:c['name']=('M' if c['group']=='moving' else 'F')+str(c['index'])
    rng.shuffle(ramps)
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
                          src[guards[n]],ramps[n]])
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
                priority[i]=.50*priority[i]+.50*miss
            elite=np.array([r['action'] for r in entries[:4]])
            mean=.22*mean+.78*elite.mean(0)
            sd=np.maximum(.055*(HIGH-LOW),.35*sd+.65*elite.std(0))
            epochs.append(dict(names=[c['name'] for c in cases],ramp=cases[7],neighbour={k:v for k,v in cases[4].items() if k not in ('prior','events')},
                               priority=priority.tolist(),records=entries))
            save(a.work/'epochs.json',dict(seed=SEED,features=FIELDS,hard=hard,epochs=epochs))
            print(n,epochs[-1]['names'],[sum(int(r['runs'][j]['passed']) for r in entries)
                                         for j in range(len(cases))],flush=True)
    save(ROOT/'training.json',dict(seed=SEED,features=FIELDS,hard=hard,epochs=epochs))


if __name__=='__main__':main()
