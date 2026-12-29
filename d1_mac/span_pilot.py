"""Repeat the development-only brake comparisons without editing the frozen corpus."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import numpy as np
import sys
from .span_data import read,courses
from .span_policy import Span,clip
from .span_trial import run

CONFIGS=[(0.,False),(.085,False),(.062,False),(.049,False),(.085,True),(.065,True)]


@contextmanager
def experimental(ramp,fade):
    original=Span.brake
    def brake(self,v,gyro,rot):
        if self.reason!='forecast' or not ramp:return super(Span,self).brake(v,gyro,rot)
        if not self.braking:self.stop_speed=max(0.,v)
        self.braking+=1
        self.veto=True
        self.stage='brake'
        self.stop_speed=max(0.,min(self.stop_speed,v+.09)-ramp)
        u=max(0.,13.79*self.stop_speed+clip(5*(self.stop_speed-v),1.5))
        legs=np.zeros((4,3))
        damping=max(0.,min(1.,(35-self.braking)/12)) if fade else 1.
        legs[:,1]=clip(rot[6]-.085*gyro[1]*damping,.17 if fade else .185)
        return np.array([0.,0.,u,0.,0.,u]),legs,0.
    Span.brake=brake
    try:yield
    finally:Span.brake=original


def case(row):
    result=[]
    for config in CONFIGS:
        with experimental(*config):
            r=run(row,('next',6),'collect')
            result.append(r['state'])
    return result


def cases():
    return [s for s,t in zip(courses('train'),read('train'),strict=True)
            if t.get('runs') and t['anchor']=='next' and t['x'][25]>=2]


if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        data=list(pool.map(case,cases()))
    print(json.dumps([dict(ramp=r,fade=f,states=Counter(a))
                      for (r,f),a in zip(CONFIGS,zip(*data),strict=True)],indent=2))
