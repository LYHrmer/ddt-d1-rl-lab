"""Development-only IMU bias sensitivity. This does not select a checkpoint.

Repeat the same route, white noise, frame losses and disturbance realizations
under each residual sensor bias. Inject before quantization, starting at reset.
Bias magnitudes are diagnostic choices, not specifications for a physical IMU.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import axis_sensor
from .axis_course import courses
from .axis_policy import ROOT
from .axis_trial import run

# (forward accelerometer in m/s², pitch gyro in rad/s)
BIASES = dict(nominal=(0.,0.), axPlus=(.01,0.), axMinus=(-.01,0.),
              gyPlus=(0.,.001), gyMinus=(0.,-.001))


def paired(job):
    row,w=job
    runs={}
    nominal=axis_sensor.Readout
    for key,(ax,gy) in BIASES.items():
        class WithBias(nominal):
            def __call__(self,packet):
                a,g,q,rate=packet
                return super().__call__(((a[0]+ax,a[1],a[2]),(g[0],g[1]+gy,g[2]),q,rate))
        with patch.object(axis_sensor,'Readout',WithBias if (ax or gy) else nominal):
            runs[key]=run(row,w,detail=True)
    return dict(scene=row,runs=runs)


def summarize(rows):
    summary={}
    for key in BIASES:
        runs=[r['runs'][key] for r in rows]
        base=[r['runs']['nominal'] for r in rows]
        shared=list(zip(base,runs,strict=True))
        summary[key]=dict(n=len(runs),fast=sum(r['fast'] for r in runs),
                          lost=sum(a['fast'] and not b['fast'] for a,b in shared),
                          gained=sum(b['fast'] and not a['fast'] for a,b in shared),
                          states=Counter(r['state'] for r in runs),
                          reasons=Counter(r['reason'] for r in runs if r['reason']),
                          medianEpisodeRMSE=np.median([r['rmse'] for r in runs],axis=0).tolist())
    return summary


def stamp():
    files=[ROOT/'actor.json',*[Path(__file__).with_name('axis_'+s+'.py') for s in
                              ('policy','trial','course','sensor','vision','motor','drift')]]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main(workers):
    frozen=stamp()
    w=json.loads((ROOT/'actor.json').read_text())['w']
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(paired,((g,w) for g in courses('dev'))),1):
            rows.append(row)
            print('axis drift',i,flush=True)
    assert stamp()==frozen
    output=dict(split='dev',sha=frozen,biasUnits=['accelX_m_s2','gyroY_rad_s'],biases=BIASES,
                rmseUnits=['x_m','y_m','vx_m_s','attitude_chord'],stats=summarize(rows),rows=rows)
    (ROOT/'drift.json').write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n')
    print(output['stats'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    main(parser.parse_args().workers)
