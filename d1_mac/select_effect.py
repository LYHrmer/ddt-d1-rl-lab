"""Compare whole-episode policies on hard cases then on the full development set."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .grip_effect import VERSION,FIELDS,ROOT
from .train_effect import archive,GUARDS,rollout
from .select_phase import save


def stats(rows,hard,source):
    fixed=sum(rows[k]['passed'] for k in hard)
    kept=sum(rows[k]['passed'] for k in GUARDS)
    lost=sum(not v['passed'] and source[k]['previous']['passed'] for k,v in rows.items())
    ok=[v for v in rows.values() if v['passed']]
    n4=sum(v['active']==4 for v in ok)
    # Preserve hard-won improvements and prevent low averages from a short stall.
    val=sum(v['reward'] for v in rows.values())+260*fixed+160*kept-155*lost+14*n4
    return dict(n=len(rows),passed=len(ok),fixed=fixed,guards=kept,lost=lost,active4=n4,
                reentries=sum(v['reentries'] for v in rows.values()),rapid=sum(v['rapid'] for v in rows.values()),
                edge=float(np.mean([v['edge'] for v in ok])),rmse=float(np.mean([v['rmse'] for v in ok])),
                score=val)


def search(work,workers,final):
    src=archive()
    dev={r['name']:r for r in json.loads((work/'development.json').read_text())}
    hard=[k for k,c in src.items() if c['loss']]
    names=hard+GUARDS
    with ProcessPoolExecutor(workers) as pool:
        if not final:
            tests=[]
            for g in range(12):
                for _ in range(360):
                    try:
                        f=work/'epochs.json'
                        e=json.loads(f.read_text())['epochs'][g]
                        break
                    except (IndexError,FileNotFoundError,json.JSONDecodeError):time.sleep(2)
                else:raise ValueError('Training did not complete')
                elite=e['records'][0]
                w=elite['action']
                results={k:v for k,v in zip(e['names'],elite['runs']) if k in names}
                todo=[k for k in names if k not in results]
                results.update(zip(todo,pool.map(rollout,[(src[k],w) for k in todo]),strict=True))
                scored=stats(results,hard,dev)
                print('screen',g,scored,flush=True)
                tests.append(dict(epoch=g,action=w,stats=scored,results=results))
                save(work/'screen.json',tests)
            return
        tests=json.loads((work/'screen.json').read_text())
        assert len(tests)==12
        warm=json.loads((ROOT/'training.json').read_text())['epochs']
        for r in tests:
            assert r['action']==warm[r['epoch']]['records'][0]['action']
        final=[]
        for c in sorted(tests,key=lambda r:-r['stats']['score'])[:3]:
            todo=[k for k in src if k not in names]
            results=dict(c['results'])
            results.update(zip(todo,pool.map(rollout,[(src[k],c['action']) for k in todo]),strict=True))
            s=stats(results,hard,dev)
            final.append(dict(epoch=c['epoch'],stats=s,results=results))
            print('final',c['epoch'],s,flush=True)
        best=max(final,key=lambda r:r['stats']['score'])
        save(ROOT/'selection.json',dict(screen=tests,final=final))
        save(ROOT/'policy.json',dict(version=VERSION,features=FIELDS,epoch=best['epoch'],
                                      action=tests[best['epoch']]['action'],
                                      probe=json.loads((ROOT/'probes.json').read_text())['model']))
        print('locked',best['epoch'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--final',action='store_true')
    a=p.parse_args()
    search(a.work,a.workers,a.final)
