"""Frozen Settle episodes for development, and fresh from-rest paired ramps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from .grip_settle import Settle,ROOT as PRIOR
from .settle_cases import KEYS,WINDOW,audit,archive as previous,history
from .reserve_cases import fresh
from .select_phase import save

ROOT=PRIOR.parent/'stair_effect'
SEED=6923418
HARD=['V12','NL17','NL26','NL27','NL30','NL87','NV13','NV16']
GUARDS=['V24','V14','Old-V54','Old-V60','Old-CL48','Old-NV43','NL38','NV36']


def archive():
    rows={}
    for split in ('focus','blind'):
        for r in json.loads((PRIOR/(split+'.json')).read_text())['rows']:
            k=r['name']
            if k in rows:raise ValueError(k)
            loss=not r['current']['passed'] and (split=='focus' or r['previous']['passed'])
            rows[k]=dict({j:r[j] for j in KEYS},name=k,prior=r['current'],loss=loss,
                         events=r['after'])
    assert [k for k,v in rows.items() if v['loss']]==HARD
    assert all(rows[k]['prior']['passed'] for k in GUARDS)
    return rows


def independent():
    used={json.dumps(c['domain'],sort_keys=True) for c in
          [*archive().values(),*previous().values(),*history().values()]}
    for c in fresh(SEED,n=96):
        key=json.dumps(c['domain'],sort_keys=True)
        if key in used:raise ValueError('Overlapping trial')
        used.add(key)
        yield dict(c,name=('EV' if c['group']=='moving' else 'EL')+str(c['index']),batch='effect')


def reference(c):
    m,e=audit(c,Settle)
    if 'prior' in c and (m!=c['prior'] or e!=c['events']):raise ValueError(c['name'])
    return dict({k:c[k] for k in KEYS},name=c['name'],previous=m,before=e)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for split,cases in [('development',list(archive().values())),('independent',list(independent()))]:
            rows=[]
            for r in pool.map(reference,cases):
                rows.append(r)
                if len(rows)%50==0:print(split,len(rows),flush=True)
            save(a.work/(split+'.json'),rows)
