"""Adaptive replay of regressed training examples with bounded local exploration."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import time
import numpy as np

from .grip_online import ROOT,LIMIT
from .grip_online_train import archived,score


def refine(source,out,pool):
    t0 = time.monotonic()
    rng = np.random.default_rng(571428)
    info = json.loads((source/'training.json').read_text())
    control = json.loads((source/'policy.json').read_text())
    init = info['selection']
    mean = np.array(control['control'])
    cases = sum(archived(),[])
    assert init['cases']==[c[0] for c in cases]
    result = np.array(init['reward'])
    # Regressions from all finalists come first. Exact performance is evaluated
    # across the complete original suite before promoting a candidate.
    order = np.argsort((result>10).sum(0),kind='stable')
    trials = []
    for i in range(30):
        candidate = np.clip(rng.normal(mean,LIMIT*(.003,.012,.025)[i%3]),-LIMIT,LIMIT)
        rows = []
        for offset in range(0,len(cases),8):
            ids = order[offset:offset+8]
            _,values = score(pool,[candidate],[cases[j] for j in ids])
            rows.extend(values[0].tolist())
            if values.min()<10:
                break
        trials.append(dict(control=candidate.tolist(),reward=rows))
        print(i,len(rows),min(rows),flush=True)
        if len(rows)==len(cases) and min(rows)>10:
            control['control'] = candidate.tolist()
            break
    info['refine'] = dict(seed=571428,order=order.tolist(),trials=trials,elapsed_s=time.monotonic()-t0)
    out.mkdir(parents=True,exist_ok=True)
    (out/'policy.json').write_text(json.dumps(control,indent=2)+'\n')
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        refine(args.source,args.out,pool)
