"""Optimise switching with hysteresis and a stable, zero-error rest state."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np

from .grip_feedback import LOW,HIGH,ROOT,FIELDS
from .train_feedback import history,trial
from .select_phase import save

SEED=176114
TARGET=['V54','V60','HV10','FV79']
GUARDS=['CL48','NV43']
EXTRA=['FL148','FL151','FL179','FV68','FV73','FV102']


def project(samples):
    z=np.clip(samples,LOW,HIGH)
    # Keep at least 0.10 score margin to release when fully settled.
    # Memory may encourage continuation but never invert the hysteresis.
    z[:,0]=np.minimum(z[:,0],-.15)
    z[:,8]=np.clip(z[:,8],-z[:,7],np.minimum(0.,-z[:,7]-z[:,0]-.10))
    return z


def refine(work,workers):
    rows=history()
    warm=json.loads((ROOT/'training.json').read_text())['epochs']
    rng=np.random.default_rng(SEED)
    winners=np.array([r['records'][0]['action'] for r in warm])
    avg=project(winners).mean(0)
    sd=(HIGH-LOW)*.135
    epochs=[]
    controls=[n for n,r in rows.items() if r['current']['passed'] and n not in TARGET+GUARDS]
    rng.shuffle(controls)
    with ProcessPoolExecutor(workers) as pool:
        for epoch in range(9):
            labels=TARGET+[GUARDS[epoch%2],EXTRA[epoch%len(EXTRA)],controls[epoch],controls[9+epoch]]
            z=rng.normal(avg,sd,(12,len(avg)))
            z[0]=avg
            z[1]=winners[epoch]
            if not epoch:z=winners
            samples=project(z)
            stream=iter(pool.map(trial,[(rows[k],w) for w in samples for k in labels]))
            records=[]
            for w in samples:
                runs=[next(stream) for k in labels]
                values=[r['reward']-2.*max(0,r['entries']-5)**1.3-26*r['rmse'] for r in runs]
                score=sum(values)+.27*sum(values[:4])+.25*min(values[:4])
                records.append(dict(score=score,action=w.tolist(),runs=runs))
            records.sort(key=lambda r:-r['score'])
            elite=np.asarray([row['action'] for row in records[:4]])
            avg=.28*avg+.72*elite.mean(0)
            sd=np.maximum(.036*(HIGH-LOW),.28*sd+.72*elite.std(0))
            epochs.append(dict(cases=labels,records=records))
            save(work/'refined.json',dict(seed=SEED,features=FIELDS,epochs=epochs))
            print(epoch,[sum(r['runs'][j]['passed'] for r in records) for j in range(len(labels))],
                  [r['state'] for r in records[0]['runs']],[r['entries'] for r in records[0]['runs']],flush=True)
    save(ROOT/'refinement.json',dict(seed=SEED,features=FIELDS,epochs=epochs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=7)
    args=p.parse_args()
    refine(args.work,args.workers)
