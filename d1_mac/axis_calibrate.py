"""Development-only startup calibration, outside the sealed policy and trials.

A static, level fixture is a physical requirement. One pose cannot identify
mount tilt separately from accelerometer bias. No correction for later bias
changes, temperature or scale-factor errors is attempted.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import axis_sensor
from .axis_course import courses
from .axis_drift import BIASES, stamp, summarize
from .axis_policy import ROOT
from .axis_sensor import Readout, sample, install
from .axis_trial import run
from .step_env import Q0
from .visual_model import make_visual_model

N = 1000
REST = np.array([0.,0.,9.81,0.,0.,0.])


def estimate_bias(packets):
    """Pure function of 2 seconds of IMU packets from a level, clamped robot."""
    imu = np.asarray([(*a,*g) for a,g,_,_ in packets],dtype=float)
    if imu.shape!=(N,6) or not np.isfinite(imu).all():
        raise ValueError('Expected 1000 complete stationary IMU samples')
    if np.any(imu.std(axis=0)>[.05]*3+[.003]*3):
        raise ValueError('Excessive motion during startup calibration')
    return imu.mean(axis=0)-REST


def correct(packet,bias):
    """Subtract the measured IMU offset. Encoder feedback is passed through."""
    a,g,q,v=packet
    return tuple(a-bias[:3]),tuple(g-bias[3:]),q,v


@lru_cache(maxsize=1)
def fixture():
    """Physical source only. Static trajectory can be reused for new readouts."""
    def hold(doc):
        install(doc)
        ET.SubElement(ET.SubElement(doc,'equality'),'weld',body1='base_link')
        # Distributed gravity support keeps the unloaded links still. The
        # inertia, IMU, camera mount and vendor meshes are the driving model's.
        for b in doc.find('worldbody').iter('body'):
            b.set('gravcomp','1')
    m=make_visual_model(d435=True,terrain=hold)
    d=mj.MjData(m)
    d.qpos[7:]=Q0  # Set initial fixture joint angles, never read by calibration.
    log=[]
    for _ in range(N):
        mj.mj_step(m,d)
        log.append(sample(d.sensordata))
    return tuple(log)


def bias_readout(seed,ax,gy):
    """Simulator-only fault source, before quantization as in axis_drift."""
    sensor=Readout(seed)
    def measure(packet):
        a,g,q,v=packet
        return sensor(((a[0]+ax,a[1],a[2]),(g[0],g[1]+gy,g[2]),q,v))
    return measure


def paired(job):
    row,w=job
    runs,offsets={},{}
    for name,(ax,gy) in BIASES.items():
        # Independent readout noise during calibration. White noise during
        # driving matches the original paired drift test sample for sample.
        measured=bias_readout(row['noise']^90837211,ax,gy)
        bias=estimate_bias(map(measured,fixture()))
        offsets[name]=bias.tolist()
        def startup(seed):
            device=bias_readout(seed,ax,gy)
            return lambda p:correct(device(p),bias)
        with patch.object(axis_sensor,'Readout',startup):
            runs[name]=run(row,w,detail=True)
    return dict(scene=row,estimatedBias=offsets,runs=runs)


def digest():
    return {**stamp(),Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'drift.json':hashlib.sha256((ROOT/'drift.json').read_bytes()).hexdigest()}


def main(workers):
    frozen=digest()
    w=json.loads((ROOT/'actor.json').read_text())['w']
    original=json.loads((ROOT/'drift.json').read_text())
    assert original['sha']==stamp() and original['split']=='dev'
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(paired,((g,w) for g in courses('dev'))),1):
            assert row['scene']==original['rows'][i-1]['scene']
            rows.append(row)
            print('calibrated',i,flush=True)
    assert digest()==frozen
    stats=summarize(rows)
    for name in BIASES:
        stats[name]['uncalibratedFast']=original['stats'][name]['fast']
    output=dict(split='dev',sha=frozen,fixtureSamples=N,hz=500,biases=BIASES,
                biasUnits=original['biasUnits'],rmseUnits=original['rmseUnits'],stats=stats,rows=rows)
    (ROOT/'calibration.json').write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n')
    print(stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    main(parser.parse_args().workers)
