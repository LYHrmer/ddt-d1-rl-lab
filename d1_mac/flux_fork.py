"""Paired causal challenge after freeze. Identical approach, opposite future motion."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import hashlib,math
import numpy as np
from . import flux_trial
from .flux_eval import simulate,save,read,digest

SEED=5071607
MODES=('flux','no_update','pulse')


def position(spec,t):
    x,travel,start,direction=spec
    f=min(1.,max(0.,(t-start)/.48))
    return x+direction*travel*f*f*(3.-2.*f)


def scenes():
    rng=np.random.default_rng(SEED)
    for i in range(16):
        x=float(rng.uniform(3.7,4.15))
        h=.11
        yield dict(name='fork'+str(i),sequence=[dict(x=x,h=h,d=.04,w=1.6,block=0.,y=0.)],
                   speed=2.1,domain=dict(mass=float(rng.uniform(.96,1.04)),mu=float(rng.uniform(.66,1.1))),
                   motions=[[x,float(rng.uniform(.07,.17)),0.,0.]])


def compare(scene):
    # Pick one common divergence time after BOTH controllers have triggered
    # in the stationary prefix. Neither the clock nor the sign is a policy input.
    with patch.object(flux_trial,'position',position):
        pilots=[simulate(scene,mode) for mode in ('flux','pulse')]
        assert all(r['actions'] for r in pilots)
        start=max(r['actions'][0]['t'] for r in pilots)+.04
        scene['motions'][0][2]=start
        results={}
        for mode in MODES:
            traces=[]
            runs=[]
            for direction in (-1,1):
                commands=[]
                def observe(s,a,first):
                    if not first:
                        commands.append(s.p.io.last_clipped.copy())
                row=dict(scene,motions=[[*scene['motions'][0][:3],direction]])
                r=simulate(row,mode,observe)
                assert r['actions'][0]['t']<start
                runs.append(r)
                traces.append(commands)
            first=next((k for k,(a,b) in enumerate(zip(*traces)) if not np.array_equal(a,b)),None)
            # Through the branch point the entire issued command stream must agree.
            assert first is None or first*.02>start-1.e-9
            results[mode]=dict(toward=runs[0],away=runs[1],first_command_delta_s=None if first is None else first*.02-start)
    return dict(scene=scene,runs=results)


def main():
    stamp=digest()
    assert stamp==read('lock')
    sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(compare,scenes()))
    assert stamp==digest() and sha==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save('fork.json',dict(lock=stamp,protocol=sha,seed=SEED,rows=rows))
    for mode in MODES:
        rr=[g['runs'][mode] for g in rows]
        print(mode,[sum(r[d]['fast'] for r in rr) for d in ('toward','away')],
              sum(r['first_command_delta_s'] is not None for r in rr),flush=True)


if __name__=='__main__':main()
