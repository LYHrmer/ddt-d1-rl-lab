"""Compare closed-loop slip against f791951 under fixed and spatially changing grip."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import unittest
import numpy as np

from . import grip_policy as previous
from .grip_online import Online,ROOT,Slip,clip,load
from .grip_online_train import archived
from .grip_train import run,samples

SEED = 281319


def surface_mu(x,mode,low=.38,high=.72,offset=0.):
    p = x-offset
    if mode=='patch':
        return low if 1.46<=p<2.76 else high
    if mode!='smooth':
        raise ValueError(mode)
    t = clip((p-.92)/1.04)
    return high+(low-high)*t*t*(3-2*t)


def apply_road(p,**settings):
    """Only the environment can access world coordinates or friction."""
    floor = p.m.geom_bodyid==0
    p.m.geom_friction[floor,0] = .05
    for w in p.w:
        p.m.geom_friction[w,0] = surface_mu(p.d.geom_xpos[w,0],**settings)


def cases():
    hard,anchor,others = archived()
    yield 'hard',hard
    yield 'previous_hard',anchor
    yield 'preserve',others
    rand = np.random.default_rng(SEED)
    yield 'heldout_fixed',[('fixed'+str(i),d,.60) for i,d in enumerate(samples(rand,40))]
    yield 'heldout_speed',[('speed'+str(i),d,rand.uniform(.56,.66)) for i,d in enumerate(samples(rand,40))]
    dynamic = []
    for i,d in enumerate(samples(rand,24)):
        low = rand.uniform(.35,.45)
        d.update(mu=rand.uniform(.70,.92),low=low,offset=rand.uniform(-.15,.15))
        dynamic.append((str(i),d,.6 if i%2==0 else rand.uniform(.56,.66)))
    for mode in ('smooth','patch'):
        yield mode,[(mode+i,dict(d,mode=mode),v) for i,d,v in dynamic]
    yield 'nominal',[('anchor'+str(i),d,.60) for i,d in enumerate((
        {},dict(mass=.95,inertia=.98,damping=1.09,mu=1.08,delay=1),
        dict(mass=1.06,inertia=1.09,damping=.90,mu=.83,delay=1)))]


def evaluate(job,trace=None):
    (index,d,cmd),new = job
    road = None
    if 'mode' in d:
        road = partial(apply_road,mode=d['mode'],high=d['mu'],low=d['low'],offset=d['offset'])
    w = load() if new else previous.load()
    actor = Online if new else previous.Grip
    return run((d,cmd,w,False),trace,controller=actor,road=road,index=index)


def compare(pool,group,trace):
    jobs = [(c,new) for c in group for new in (False,True)]
    results = list(pool.map(evaluate,jobs))
    rows = [dict(index=i,domain=d,command=v,old=a,new=b)
            for (i,d,v),a,b in zip(group,results[::2],results[1::2])]
    if trace:
        trace.mkdir(parents=True,exist_ok=True)
        for v,new in [('old',False),('new',True)]:
            with (trace/(v+'.json')).open('w') as f:
                for c,r in zip(group,rows):
                    q = evaluate((c,new),f)
                    for k,x in q.items():
                        if k in ('peakW','peak100W','batteryJ'):
                            np.testing.assert_allclose(x,r[v][k],rtol=1e-11)
                        else:
                            assert x==r[v][k],(k,x,r[v][k])
    counts = dict(n=len(group),regressions=sum(r['old']['passed'] and not r['new']['passed'] for r in rows))
    for v in ('old','new'):
        counts[v] = dict(passed=sum(r[v]['passed'] for r in rows),falls=sum(r[v]['state']=='fallen' for r in rows),
                         max_pitch_deg=max(r[v]['peak_pitch_deg'] for r in rows),
                         active=sum(bool(r[v]['active_ticks']) for r in rows))
    return dict(summary=counts,rows=rows)


class OnlineTests(unittest.TestCase):
    def test_air_and_renewal(self):
        filter = Slip()
        for _ in range(30):
            self.assertEqual(filter.sense([3.,.6],[0.,0.,100.,100.],.6,0.),0.)
            self.assertEqual(filter.sense([3.,.6],[500.,500.,100.,100.],.6,0.),0.)
        for _ in range(10):
            filter.sense([.72,.6],[80.]*4,.6,0.)
        self.assertGreater(filter.risk,.95)
        for _ in range(600):
            filter.sense([.60,.6],[80.]*4,.6,0.)
        self.assertLess(filter.risk,.18)
        filter.reset()
        self.assertEqual(filter.risk,0.)

    def test_surfaces(self):
        self.assertAlmostEqual(surface_mu(.92,'smooth'),.72)
        self.assertAlmostEqual(surface_mu(1.44,'smooth'),.55)
        self.assertAlmostEqual(surface_mu(1.96,'smooth'),.38)
        self.assertEqual(surface_mu(1.5,'patch'),.38)
        self.assertEqual(surface_mu(2.76,'patch'),.72)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--trace',type=Path)
    args = parser.parse_args()
    report = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for label,group in cases():
            result = compare(pool,group,args.trace if label=='hard' else None)
            report[label] = result
            print(label,result['summary'],flush=True)
    (ROOT/'evaluation.json').write_text(json.dumps(dict(seed=SEED,results=report),indent=2)+'\n')
    unittest.main(argv=[__file__])
