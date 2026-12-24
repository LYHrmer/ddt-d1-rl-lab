"""Measure support around the third speed change, with a common clock for both policies."""
import argparse
import json
from pathlib import Path

import numpy as np

from .stride_replay import native
from .relay_audit import digest
from .stride_policy import FILE
from .step_env import DT


def summarize(frames, start, stop):
    # Do not pad a stalled robot with samples or score its frozen last frame.
    samples = frames[round(start/DT):round(stop/DT)]
    if len(samples) != round((stop-start)/DT):
        raise ValueError('Comparison window exceeds the recorded trajectory')
    f = np.array([row['load'] for row in samples], dtype=float)
    axle = np.column_stack([f[:,:2].sum(axis=1),f[:,2:].sum(axis=1)])
    share = axle[:,0]/np.maximum(1., axle.sum(axis=1))
    return dict(start_s=start, end_s=stop, samples=len(samples),
                progress_m=frames[round(stop/DT)]['q'][0]-samples[0]['q'][0],
                mean_front_share=float(share.mean()),
                front_unloaded_ms=int(round((axle[:,0]<=20.).sum()*DT*1000)),
                rear_unloaded_ms=int(round((axle[:,1]<=20.).sum()*DT*1000)),
                both_loaded_ms=int(round((axle.min(axis=1)>20.).sum()*DT*1000)),
                mean_abs_share_step=float(np.abs(np.diff(share)).mean()))


def measure(out):
    reports, traces = native()
    data = dict(seed=48131, speed=.68, switches=reports['new']['switches'],
                layout=reports['old']['layout'], stride_sha256=digest(FILE), threshold_n=20.,
                dt=DT, windows=[{arm:summarize(traces[arm], start, stop) for arm in traces}
                                for start, stop in [(8.,9.), (9.,10.), (9.,11.5)]])
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print(data['windows'][1])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    measure(p.parse_args().out)
