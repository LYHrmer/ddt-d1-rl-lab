"""Optimise a per-tick stair control policy by episodic cross-entropy search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .grip_feedback import Feedback,ROOT,LOW,HIGH,FIELDS
from .phase_cases import ROOT as OLD,measure
from .select_phase import save

SEED=945151
BATCH={'transfer':'T','confirmation':'C','blind':'','unseen':'N',
       'independent':'H','replicate':'R','validation':'F'}
SURFACE={'brake':'B','moving':'V','fresh':'L'}


def history():
    rows={}
    for fn in ('archive','blind'):
        for c in json.loads((OLD/(fn+'.json')).read_text())['rows']:
            label=BATCH[c['batch']]+SURFACE[c['group']]+str(c['index'])
            if label in rows:raise ValueError(label)
            rows[label]={k:c[k] for k in ('group','domain','start','end','onset_s','duration_s',
                                           'batch','index','current','wheel','previous')}
    return rows


def trial(job):
    c,w=job
    r,a=measure(c,Feedback,weights=w)
    n=r['active_steps']
    caps=r['front_abs_ms']+r['rear_abs_ms']
    reward=(125*r['passed']+10*r['end_x_m']+5*n+12*(r['passed'] and n==4)
            -96*r['speed_rmse_mps']-31*r['p95_mps']-.39*r['peak_pitch_deg']
            -.020*r['upward_Ns']-.013*caps-.6*a.entries-.021*a.active_ticks)
    return dict(state=r['state'],passed=r['passed'],active=n,rmse=r['speed_rmse_mps'],
                pitch=r['peak_pitch_deg'],reward=reward,caps=caps,entries=a.entries,exits=a.exits,
                changes=a.changes,reentries=a.reentries)


def search(work,workers):
    rows=history()
    rng=np.random.default_rng(SEED)
    guards=['HV10','FV79','CL48','NV43']
    targets=['V54','V60']
    for state in ('fallen','stall','finish'):
        group=[k for k,c in rows.items() if c['current']['state']==state and k not in targets+guards]
        rng.shuffle(group)
        if state=='fallen':falls=group
        elif state=='stall':stalls=group
        else:ok=group
    # Initial mean only. Both directions of switching and the signed action
    # distribution are optimised jointly from whole-episode simulation rewards.
    mean=np.array([-.51,1.,1.,.33,.12,.15,.08,.29,-.28,
                   1.2,.48,.5,.63,.1,.02,-.04,-.02,.06,-.03,.04,.28,.04,.31])
    sd=(HIGH-LOW)*.265
    epochs=[]
    with ProcessPoolExecutor(workers) as pool:
        for generation in range(12):
            labels=targets+[guards[generation%4],guards[(generation+1)%4],
                            falls[generation],stalls[generation],ok[generation]]
            samples=np.clip(rng.normal(mean,sd,(16,len(mean))),LOW,HIGH)
            samples[0]=mean
            stream=iter(pool.map(trial,[(rows[k],w) for w in samples for k in labels]))
            records=[]
            for w in samples:
                runs=[next(stream) for k in labels]
                values=[r['reward'] for r in runs]
                score=sum(values)+.65*sum(values[:2])+.40*min(values[:2])
                records.append(dict(score=score,action=w.tolist(),runs=runs))
            records.sort(key=lambda row:-row['score'])
            elite=np.asarray([row['action'] for row in records[:5]])
            mean=.2*mean+.8*elite.mean(0)
            sd=np.maximum(.055*(HIGH-LOW),.3*sd+.7*elite.std(0))
            epochs.append(dict(cases=labels,records=records))
            save(work/'epochs.json',dict(seed=SEED,features=FIELDS,epochs=epochs))
            print(generation,[sum(r['runs'][j]['passed'] for r in records) for j in range(7)],
                  [r['state'] for r in records[0]['runs']],flush=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/'training.json',dict(seed=SEED,features=FIELDS,epochs=epochs))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('--workers',type=int,default=7)
    args=cli.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    search(args.work,args.workers)
