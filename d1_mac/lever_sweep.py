"""Development sweep on a separate stream. Only sensor phase reaches each residual."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json,time
from pathlib import Path
import numpy as np
from .span_eval import simulate
from .lever_course import courses

ROOT=Path(__file__).parent/'results/lever'
BANK=[(0,0,0,0,0,0),(-.055,-.14,0.,0.,0.,37),(-.08,-.25,.04,-.03,0.,39),
      (.04,-.28,-.01,-.03,-5.,38),(-.14,-.22,.05,-.02,-6.,38),
      (.08,-.31,.04,-.02,-6.,37),(-.09,-.32,-.02,.08,-7.,36),
      (-.05,-.18,.02,-.04,-10.,35)]

def apply(f,a,legs,option):
    sr,kr,sf,kf,trim,end=option
    if 21<=f<end:
        gate=min(1.,(f-21)/5.,(end-f)/4.)
        legs[2:,1]+=sr*gate
        legs[2:,2]+=kr*gate
        legs[:2,1]+=sf*gate
        legs[:2,2]+=kf*gate
        if f<31:a[2::3]+=trim*gate


def trial(row):
    trials=[]
    for option in BANK:
        def trace(s,b,first):
            if not first:return
            update=b.update
            def command(*args):
                a,legs,steer=update(*args)
                if not b.veto:apply(b.phase,a,legs,option)
                return a,legs,steer
            b.update=command
        r=simulate(row,'span',trace)
        trials.append(dict(state=r['state'],fast=r['fast'],contacts=r['contacts'],end=r['end'],gap=r['bodyMin'],peak=r['peak'],reason=r['reason']))
    return dict(name=row['name'],runs=trials)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    t=time.time()
    with ProcessPoolExecutor(7) as pool:
        rows=[]
        for v in pool.map(trial,courses('pilot')):
            rows.append(v)
            if len(rows)%8==0:print(len(rows),round(time.time()-t,1),flush=True)
    (ROOT/'pilot.json').write_text(json.dumps(dict(bank=BANK,rows=rows),allow_nan=False,separators=(',',':'))+'\n')
    for i,group in enumerate(zip(*(r['runs'] for r in rows))):
        print(i,Counter(r['state'] for r in group),np.mean([r['peak'] for r in group]),np.mean([r['gap'][0][1] for r in group]))
