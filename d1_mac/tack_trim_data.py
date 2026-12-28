"""Supplemental camera/foot training, deliberately close central blockers."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .tack_data import generate,box,trial
from .tack_trim import Trim,ROOT,CAPS


def difficult():
    rng=np.random.default_rng(830596)
    def u(a,b):
        return round(rng.uniform(a,b),5)
    for i in range(44):
        w=u(1.24,1.84)
        a=dict(x=u(2.43,2.72),y=u(-.055,.055),block=u(.63,.94),w=w,d=u(.029,.055),h=u(.073,.098))
        b=dict(x=a['x']+u(4.63,5.75),y=u(-.05,.05),block=0.,w=u(1.02,1.68),d=u(.036,.054),h=u(.036,.067))
        c=dict(x=b['x']+u(4.6,5.6),y=u(-.05,.05),block=0.,w=u(1.01,1.69),d=u(.035,.05),h=u(.095,.108))
        sign=1 if i%2 else -1
        wings=[]
        for s,d,lo in ((sign,u(.82,1.31),w/2+u(.335,.59)),(-sign,a['block']+.08+u(.82,1.21),u(.55,1.04))):
            l=u(.15,.33)
            wings.append(box('wall',a['x']+d+l,s*(lo+2.55)/2,l,(2.55-lo)/2,u(.49,.64)))
        yield dict(name='trim_train'+str(i),sequence=[a,b,c],wings=wings,decision=0,
                   speed=u(.44,.77),domain={k:u(.96,1.04) for k in ('mass','inertia','damping')})


def collect(row):
    first=trial(row,Trim(force=0))
    if not any('feedback' in e for e in first['events']):
        runs=[first]
    else:
        runs=[first]+[trial(row,Trim(force=i)) for i in range(1,len(CAPS))]
    return dict(scene=row,runs=runs)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for split,rows in [('train',difficult()),('dev',generate('dev'))]:
            with (ROOT/(split+'.jsonl')).open('x') as f:
                for g in pool.map(collect,rows):
                    print(json.dumps(g,separators=(',',':')),file=f,flush=True)
                    print(g['scene']['name'],''.join('+' if r['passed'] else r['state'][0] for r in g['runs']),flush=True)
