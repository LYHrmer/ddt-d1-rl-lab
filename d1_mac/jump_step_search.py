"""Reproduce the narrow-bar step fit with python -m d1_mac.jump_step_search.

The C++ worker scores simulated clearance quickly. The installed tables are
read-only. Run test_jump_step for validation against the collidable strip.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from .drive_server import Session
from .jump_step import _AXLES
from .step_env import DT, Plant, scene


def build(directory):
    root = Path(mj.__file__).parent
    library = next(root.glob('libmujoco*.dylib' if sys.platform == 'darwin' else 'libmujoco.so*'))
    out = directory/'step.so'
    subprocess.run(['c++', '-std=c++17', '-O3', '-fPIC', '-shared', '-I'+str(root/'include'),
                    str(Path(__file__).with_suffix('.cpp')), str(library), '-Wl,-rpath,'+str(root),
                    '-o', str(out)], check=True)
    run = C.CDLL(str(out)).rollout
    ptr, num, val = C.c_void_p, C.c_int, C.c_double
    run.argtypes = [ptr, ptr, num, num, ptr, num, num, val, val, ptr]
    run.restype = None
    return run


def warm_start():
    s = Session('nav_hub')
    for i in range(145):
        s.command({'speed':.72}, i*DT)
        s.step(i*DT)
    p = Plant(scene(False))
    for key in ('qpos', 'qvel', 'qacc_warmstart'):
        getattr(p.d,key)[:] = getattr(s.p.d,key)
    mj.mj_forward(p.m,p.d)
    return p


def fit(run, p, jobs):
    # P1-style symmetric prior. Shift, then seven thigh/calf/wheel triples.
    axle = [0., .04,-.08,0., -.10,.20,2., .22,-.4,3., .10,-.4,3.,
            -.07,-.4,3., -.05,-.16,2., .03,-.05,1.]
    best = np.tile(axle,2)
    best[0] = -.035
    scale = np.tile(np.r_[.022,np.tile([.065,.075,1.],7)],2)
    cap = np.tile(np.r_[.14,np.tile([.25,.4,6.],7)],2)

    def scores(pop, bias, margin, penalty):
        stats = np.empty((len(pop),10))
        shift = rng.uniform(-.007,.007)
        run(p.m._address,p.d._address,p.w[0],p.w[2],pop.ctypes.data,len(pop),
            jobs,shift,bias,stats.ctypes.data)
        a,b,c,d,pitch,low,high,err,air,last = stats.T
        v = .80
        return (48*np.minimum(np.minimum(a,b),margin)
                +12*np.minimum(a,margin)+12*np.minimum(b,margin)
                +.18*(np.minimum(c,.04)+np.minimum(d,.04))
                -.80*pitch-.22*err-.12*np.maximum(0,high-v-.15)
                -.22*np.maximum(0,v-low-.15)-penalty*air-.02*np.abs(last-v))

    # Establish clearance, then increase the cost of losing all ground
    # support. In each stage include independent ±5 mm localisation biases.
    for seed, iterations, sigma, robust, margin, penalty in [
            (18735, 25, 1., 16, .025, .55), (98603, 31, .5, 9, .020, 8.)]:
        rng = np.random.default_rng(seed)
        for i in range(iterations):
            pop = np.clip(best+rng.normal(size=(64,len(best)))*scale*sigma,-cap,cap)
            pop[0] = best
            score = scores(pop,0.,margin,penalty)
            if i>robust:
                left = scores(pop,-.005,margin,penalty)
                right = scores(pop,.005,margin,penalty)
                score = .34*score+.22*(left+right)+.22*np.minimum(left,right)
            best = pop[np.argsort(score)[::-1][:9]].mean(axis=0)
            sigma = max(.055,sigma*.94)
            if i%6 == 0:
                print(seed,i,round(score.max(),4),file=sys.stderr,flush=True)
    return [(round(float(row[0]+offset),6), tuple(tuple(round(float(x),6) for x in triple)
             for triple in row[1:].reshape(7,3))) for row,offset in zip(best.reshape(2,22),(.175,-.201))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=5,choices=range(1,65),metavar='1-64')
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        result = fit(build(Path(temp)),warm_start(),args.jobs)
    print(json.dumps(result))
    if tuple(result) != _AXLES:
        raise SystemExit('Fit differs from the deployed knots. Check compiler, NumPy and MuJoCo versions.')
