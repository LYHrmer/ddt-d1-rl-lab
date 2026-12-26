"""Recompute two finalists on the complete previous release, before admission training."""
import json
import time
from pathlib import Path
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .select_margin import trial,screen
from .margin_cases import history


def choose(records,round_id,first=None):
    def metric(row):
        # Rank from-rest results, giving both recurring post-braking failures
        # the same extra weight as in the training curriculum.
        focus=sum(r[0] for r in row['results'][5:7])
        return row['score']+90*focus
    if round_id==0:
        return max(records[:4],key=metric)
    def merit(row):
        extra=sum(int(a[0] and not b[0]) for a,b in zip(row['results'][:22],first['results'][:22]))
        return metric(row)+extra*71.
    return max(records[4:],key=merit)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--round',type=int,choices=(0,1),required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    n=args.round
    for _ in range(500):
        try:
            records=json.loads((args.work/'screen.json').read_text())
            if len(records)>=(4,12)[n]:break
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(3)
    else:raise RuntimeError('Incomplete finalist list')
    selected=choose(records,n,choose(records,0))
    k=selected['epoch']
    w=np.asarray(selected['action'])
    print('Selected',n,k,flush=True)
    cases=list(history())
    known=json.loads((args.work/f'screen-{k}.json').read_text())
    scores=dict(zip(screen(),known,strict=True))
    pending=[i for i in range(len(cases)) if i not in scores]
    with ProcessPoolExecutor(args.workers) as pool:
        outputs=pool.map(trial,[(cases[i],w) for i in pending])
        for i,r in zip(pending,outputs,strict=True):
            scores[i]=r
            if len(scores)%64==0:print(n,len(scores),flush=True)
    rows=[scores[i] for i in range(len(cases))]
    (args.work/f'finalist{n}.json').write_text(json.dumps(dict(epoch=k,rows=rows),allow_nan=False))
    print('Finished',n,sum(row['metrics']['passed'] for row in rows),flush=True)
if __name__=='__main__':main()
