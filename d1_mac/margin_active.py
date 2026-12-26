"""Select a third alternative from full-active rollouts on the recurring pitch failure."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np
from .margin_cases import history,ROOT
from .select_margin import trial,score,screen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    training=json.loads((a.work/'epochs.json').read_text())
    cases=list(history())
    hard=[i for i,c in enumerate(cases) if c['batch']=='blind' and not c['previous']['passed']]
    fall=next(i for i in hard if cases[i]['previous']['state']=='fallen')
    alts=[]
    for epoch,e in enumerate(training['epochs']):
        if fall not in e['cases']:continue
        j=e['cases'].index(fall)
        for rank,x in enumerate(e['records']):
            result=x['rollouts'][j]
            if result[0] and result[2]==4:alts.append((epoch,rank,x['action']))
    # Evaluate the previous regressions and a cross-section of successful runs.
    suite=hard+[i for i in screen() if cases[i]['previous']['passed']][::3]
    suite.extend(i for i in screen() if not cases[i]['previous']['passed'] and i not in hard
                 and cases[i]['batch']=='unseen' and cases[i]['group']=='fresh')
    records=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for epoch,rank,w in alts:
            rows=list(pool.map(trial,[(cases[i],np.array(w)) for i in suite]))
            metrics=[r['metrics'] for r in rows]
            quality=sum(score(r)+6*(r['active_steps']==4) for r in metrics)
            full=metrics[suite.index(fall)]['active_steps']==4 and metrics[suite.index(fall)]['passed']
            records.append(dict(epoch=epoch,rank=rank,action=w,full=full,score=quality,
                                passed=sum(r['passed'] for r in metrics),active=[r['active_steps'] for r in metrics]))
        best=max(records,key=lambda r:(r['full'],r['score']))
        print('third',best['epoch'],best['rank'],best['passed'],best['active'],flush=True)
        (ROOT/'active.json').write_text(json.dumps(dict(ids=suite,records=records,selected=best))+'\n')
        w=np.asarray(best['action'])
        out=[]
        for r in pool.map(trial,[(c,w) for c in cases]):
            out.append(r)
            if len(out)%96==0:print('third',len(out),flush=True)
        (a.work/'finalist2.json').write_text(json.dumps(dict(epoch=best['epoch'],rank=best['rank'],
                       action=best['action'],rows=out),allow_nan=False))
        print('Finished',sum(r['metrics']['passed'] for r in out),flush=True)

if __name__=='__main__':main()
