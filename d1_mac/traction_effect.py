"""Factorial ablation at #44112, plus a shadow controller on identical observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from .quad_policy import Quad
from .traction_policy import Traction, load, KEYS
from .traction_audit import run, checks


class LoadOnly(Traction):
    """Keep instantaneous load assistance, discard stored height innovations."""
    surface=Quad.surface


class Compare(Traction):
    """Shadow pilot never actuates. Its own flex memory follows its own commands."""
    def __init__(self):
        super().__init__()
        self.shadow=LoadOnly()
        self.trace=[]

    def step(self,*args):
        self.shadow.force=self.force
        self.shadow.hubs=self.hubs
        ref=self.shadow.step(*args)[0]
        result=super().step(*args)
        self.trace.append([*self.correction,*(-result[0][2:,2]),*(-ref[2:,2])])
        return result


def assess():
    hashes=checks()
    rows={}
    pilot=Compare()
    params=load().copy()
    params[[KEYS.index(key) for key in ('shift','support')]]=0.
    for label,controller in [('neither',Traction(feedback=False)),('height_only',Traction(params)),
                             ('load_only',LoadOnly()),('both',pilot)]:
        def start(s):
            if s.quad is not controller:
                s.quad=controller  # At t=0, before the first drive tick.
        r=run('quad_cross',44112,callback=start)
        rows[label]=r
        print(label,r['terminal'],r['yaw_deg'],r['slip_rms_mps'],r['early'],flush=True)
    if checks()!=hashes or len({r['layout'] for r in rows.values()})!=1:
        raise ValueError('Unpaired trial')
    trace=np.array(pilot.trace)
    diff=np.abs(trace[:,2:4]-trace[:,4:])
    tick,side=map(int,np.unravel_index(diff.argmax(),diff.shape))
    shadow=dict(rear_samples=int(diff.size),above_1_mrad=int((diff>.001).sum()),
                max_change_rad=float(diff.max()),peak_side=('left','right')[side],
                peak_command_tick=tick+1,peak_applied_tick=tick+2,
                corrected_rad=float(trace[tick,2+side]),raw_rad=float(trace[tick,4+side]),
                columns=['left_delta_m','right_delta_m','left_knee_rad','right_knee_rad',
                         'left_without_map_rad','right_without_map_rad'],
                trace=np.round(trace,8).tolist())
    print({k:v for k,v in shadow.items() if k not in ('trace','columns')})
    return dict(**hashes,rows=rows,shadow=shadow)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    dest=parser.parse_args().out
    result=assess()
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
