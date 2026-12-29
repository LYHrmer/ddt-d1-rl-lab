"""Paired Monte Carlo rollouts under common random numbers."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,time
from .prism_trial import run
from .prism_course import courses
from .prism_policy import OPTIONS

ROOT=Path(__file__).parent/'results/prism'


def save(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def collect(row):
    state=None
    runs=[]
    for i in range(len(OPTIONS)):
        r=run(row,i,'fixed')
        if not r['actions']:
            assert not i
            return dict(name=row['name'],state=r['state'])
        e=r['actions'][0]
        x=[e[k]['x'] for k in ('early','decision')]
        if i==0:state=x
        assert state==x
        l=r['rails'][0]
        runs.append(dict(fast=r['fast'],state=r['state'],hits=r['contacts'],gaps=r['bodyMin'][0],
                         peak=r['peak'],recovery=r['recovery'],energy=r['end']['joules'],
                         speed=l['speed'],lift=l['lift'],stage=e['stages'],y=r['end']['y']))
    return dict(name=row['name'],x=state,runs=runs)


if __name__=='__main__':
    split=sys.argv[1]
    if split=='train':assert not (ROOT/'lock.json').exists()
    if split=='probe':
        from .prism_eval import check
        check()
    assert split in ('pilot','train','probe')
    start=time.time()
    rows=[]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for r in pool.map(collect,courses(split)):
            rows.append(r)
            if len(rows)%8==0:print(split,len(rows),round(time.time()-start,1),flush=True)
    save(split,rows)
