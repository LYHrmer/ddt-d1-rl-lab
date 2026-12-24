"""Compare finalists on all historical cases that activate the residual."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .mixed_eval import write_csv
from .range_audit import baseline,unpack,verify_screen
from .range_policy import save
from .range_train import full,validation_cases


def select(fit,screen,jobs):
    start=perf_counter()
    data=json.loads(screen.read_bytes())
    verify_screen(data)
    prior=baseline()
    report=json.loads((fit/'fit.json').read_bytes())
    with np.load(fit/'search.npz',allow_pickle=False) as f:
        options=f['options']
    with (fit/'validation.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    known=validation_cases()
    active=list(map(unpack,data['active']))
    remaining=[c for c in active if c not in known]
    trials={}
    for j in range(len(options)):
        for case,row in zip(known,(r for r in rows if int(r['member'])==j),strict=True):
            assert (row['name'],int(row['seed']),float(row['speed']),())==case
            trials[j,case]=dict(stable=row['stable']=='True',early=int(row['early']),rear=int(row['rear']))
    work=[(j,c) for c in remaining for j in range(len(options))]
    log=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for (j,c),r in zip(work,pool.map(full,[(c,options[j]) for j,c in work]),strict=True):
            trials[j,c]=r
            log.append(dict(member=j,switches=json.dumps(c[3],separators=(',',':')),**r))
    write_csv(fit/'regression.csv',log)
    ranked=[]
    for candidate in report['candidates']:
        j=candidate['member']
        metrics={}
        for group,subset in [('speed',[c for c in active if c[1]==52101]),
                             ('fixed',[c for c in active if c[1]!=52101 and not c[3]]),
                             ('variable',[c for c in active if c[3]])]:
            before=[prior[c] for c in subset]
            after=[trials[j,c] for c in subset]
            metrics[group]=[sum(r['early'] for r in after)-sum(r['early'] for r in before),
                            sum(r['rear'] for r in after)-sum(e['early'] for r in before for e in r['events'] if e['leg']>=2)]
        ranked.append(dict(**candidate,**metrics,regressions=sum(prior[c]['stable'] and not trials[j,c]['stable'] for c in active)))
    def rank(r):
        preserved=[v for g in ('fixed','variable') for v in r[g]]
        return (r['anchors'],-r['regressions'],r['stable'],r['margin']>=3.,
                min(0,*preserved),sum(min(0,v) for v in preserved),sum(r['speed'])+sum(preserved),r['score'])
    ranked.sort(key=rank,reverse=True)
    result=dict(chosen=ranked[0],candidates=ranked,evaluations=len(log),elapsed_s=perf_counter()-start)
    (fit/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    save(fit/'selected.json',options[ranked[0]['member']])
    for row in ranked:
        print(row['member'],row['regressions'],row['speed'],row['fixed'],row['variable'],round(row['margin'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fit',type=Path)
    p.add_argument('screen',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    a=p.parse_args()
    select(a.fit,a.screen,a.jobs)
