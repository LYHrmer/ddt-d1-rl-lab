"""Six simultaneous biases on the predeclared secondary subset, without tuning."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import hashlib
import numpy as np
from . import axis_sensor
from .axis_sensor import Readout
from .axis_calibrate import fixture,estimate_bias,correct
from .axis_eval import read,save,simulate,digest,describe,courses


def instrument(seed,offset):
    # Backend fault injection only. No reference to offset in the correction.
    noise=Readout(seed)
    def measure(raw):
        a,g,q,v=raw
        return noise((a+offset[:3],g+offset[3:],q,v))
    return measure


def paired(job):
    scene,offset=job
    bench=instrument(scene['noise']^90837211,offset)
    calibration=estimate_bias(map(bench,fixture()))
    runs={}
    for arm in ('axis','raw','rule'):
        def meter(seed):
            device=instrument(seed,offset)
            if arm=='raw':return device
            return lambda raw:correct(device(raw),calibration)
        with patch.object(axis_sensor,'Readout',meter):
            runs[arm]=simulate(scene,'rule' if arm=='rule' else 'axis')
    return dict(scene=scene,offset=offset.tolist(),estimated=calibration.tolist(),runs=runs)


def stamp():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path(__file__).with_name('axis_calibrate.py'))}


if __name__=='__main__':
    lock=read('lock')
    assert lock==digest()
    frozen=stamp()
    scenes=list(courses('test'))[:16]+list(courses('stress'))[:16]
    offsets=np.random.default_rng(753301).uniform(-1,1,(32,6))*np.array([.01]*3+[.001]*3)
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(paired,zip(scenes,offsets,strict=True)))
    assert lock==digest() and stamp()==frozen
    stats=describe(rows)
    save('offset.json',dict(lock=lock,experiment=frozen,stats=stats,rows=rows))
    print({k:v['success'] for k,v in stats.items()})
