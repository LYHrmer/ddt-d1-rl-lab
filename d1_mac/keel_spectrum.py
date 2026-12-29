"""Exploratory only: change sensor drift frequencies after freezing control.

Same 24 development routes. Never pooled with the independent study.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from unittest.mock import patch
import numpy as np
from .keel_course import courses
from .keel_eval import digest,simulate,read,save
from . import keel_trial


def compare(job):
    row,omega,phase=job
    class ChannelDrift(keel_trial.DriftingIMU):
        def __call__(self,packet):
            a,g,q,dq=packet
            offset=self.offset+self.amplitude*np.sin(omega*(self.n*.002)+phase)
            self.n+=1
            return self.readout((a+offset[:3],g+offset[3:],q,dq))
    with patch.object(keel_trial,'DriftingIMU',ChannelDrift):
        runs={k:simulate(row,k) for k in ('keel','inertial')}
    return dict(scene=row,omega=omega.tolist(),phase=phase.tolist(),runs=runs)


if __name__=='__main__':
    lock=read('lock')
    assert lock==digest()
    rng=np.random.default_rng(5812081)
    jobs=[(r,rng.uniform(.12,2.4,6),rng.uniform(-np.pi,np.pi,6)) for r in courses('dev')]
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(compare,jobs))
    states={k:Counter(r['runs'][k]['state'] for r in rows) for k in ('keel','inertial')}
    passed={k:sum(r['runs'][k]['fast'] for r in rows) for k in states}
    assert lock==digest()
    save('spectrum.json',dict(lock=lock,split='dev',postHoc=True,states=states,fast=passed,rows=rows))
    print(states,passed)
