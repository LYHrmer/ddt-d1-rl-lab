"""Paired release regression and independent low-friction evaluation on native MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import unittest

import numpy as np

from .grip_wide import ROOT, Wide, load, predict
from .grip_wide_train import archive, baseline
from .grip_load_train import road
from .grip_train import run, samples

SEED=713928


def fresh():
    rng=np.random.default_rng(SEED)
    # Spread command samples over the full interval, including the shoulders.
    for i,d in enumerate(samples(rng,128)):
        v=.45+.35*(i+rng.random())/128
        yield dict(group='fresh',index=f'fresh{i}',domain=d,command=v)
    for i,d in enumerate(samples(rng,48)):
        d.update(mu=rng.uniform(.70,.92),low=rng.uniform(.35,.45),offset=rng.uniform(-.15,.15),
                 mode='smooth' if i%2==0 else 'patch')
        yield dict(group='moving',index=f'moving{i}',domain=d,command=rng.uniform(.45,.80))


def current(c,weights=None,detail=True):
    d=c['domain']
    agent=Wide(weights)
    r=run((d,c['command'],True,False),controller=lambda _:agent,road=road(d),index=c['index'],
          audit=True,stage_detail=detail)
    r['interventions']=agent.count
    return r


def observation(c,trace):
    j=np.flatnonzero(trace[:-2,0])
    x=trace[:,[0,*range(1,24),25,27,28]]
    x[:,0]=c['command']
    if not j.size:
        return np.zeros(5).tolist()
    both=np.column_stack((x[j],x[np.maximum(0,j-1)]))
    pred=predict(both,load()[0])
    y=(trace[j+1,5:7]+trace[j+2,5:7])/2
    return [int(len(j)),float(abs(trace[j,3:5]-y).sum()/2),float(abs(pred[:,:2]-y).sum()/2),
            float(trace[j,23].sum()),float(pred[:,2].sum())]


def reference(c):
    return baseline(c,True)


def record(c,old,trace,new):
    return dict(index=c['index'],group=c['group'],domain=c['domain'],command=c['command'],
                previous=old,current=new,forecast=observation(c,trace))


def summary(rows):
    names=('previous','current')
    matched=[r for r in rows if all(r[k]['passed'] for k in names)]
    fixed=[r['index'] for r in rows if not r['previous']['passed'] and r['current']['passed']]
    lost=[r['index'] for r in rows if r['previous']['passed'] and not r['current']['passed']]
    still=[r['index'] for r in rows if not r['current']['passed']]
    data=dict(n=len(rows),matched=len(matched),fixed=fixed,lost=lost,remaining=still)
    # Command ramp trials audit contact and motion without logging model targets.
    if rows and 'forecast' in rows[0]:
        n,o,u,e,f=np.sum([r['forecast'] for r in rows],0)
        data.update(predictions=int(n),old_MAE=o/n,new_MAE=u/n,old_estimate=e/n,new_estimate=f/n)
    # A higher lift rate changes the mix of risers in the per-active average.
    # Also compare the exact same riser, in the same run, active on both sides.
    common = [(r,j) for r in matched for j in range(4)
              if all('stages' in r[k] and r[k]['stages'][j]['active'] for k in names)]
    data['shared_active'] = len(common)
    for k in names:
        ok=[r[k] for r in rows if r[k]['passed']]
        src=[r[k] for r in matched]
        target=dict(passed=len(ok),active=sum(r['active_steps'] for r in ok),
                    active4=sum(r['active_steps']==4 for r in ok),
                    matched_active=sum(r['active_steps'] for r in src))
        if not src:
            data[k]=target
            continue
        for m in ['peak_pitch_deg','upward_Ns','front_Ns','speed_rmse_mps','batteryJ']:
            target[m]=float(np.mean([r[m] for r in src]))
        if all('stages' in r for r in src):
            active=[s['upward_Ns'] for r in src for s in r['stages'] if s['active']]
            if active:
                target['active_mean_Ns']=float(np.mean(active))
            if common:
                target['shared_active_Ns']=float(np.mean([r[k]['stages'][j]['upward_Ns'] for r,j in common]))
        data[k]=target
    return data


def publish(out,rows):
    history=rows[:597]
    groups={'all_history':history, 'retained':history[:469], 'wide':history[469:],
            'hard':[r for r in history if not r['previous']['passed']],
            'fresh':rows[597:725], 'moving':rows[725:]}
    if [len(v) for v in groups.values()]!=[597,469,128,15,128,48]:
        raise ValueError('Incomplete native stair sample')
    stats={k:summary(v) for k,v in groups.items()}
    data=dict(baseline='09c27a4',seed=SEED,summary=stats,history=history,held=rows[597:])
    out.mkdir(parents=True,exist_ok=True)
    (out/'evaluation.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    for k,s in stats.items():
        print(k,s['previous']['passed'],s['current']['passed'],s['n'],s['remaining'])


def pair(case):
    r,trace=reference(case)
    if 'new' in case and {k:v for k,v in r.items() if k!='stages'}!=case['new']:
        raise ValueError('Unexpected baseline',case['index'])
    result=current(case)
    if case.get('group') not in ('wide','repeat','fresh','moving'):
        r.pop('stages')
        result.pop('stages')
    return record(case,r,trace,result)


class TestWide(unittest.TestCase):
    def test_model(self):
        m,ctrl=load()
        self.assertEqual(ctrl.shape,(3,12))
        self.assertFalse(ctrl.flags.writeable)
        v=np.zeros(54)
        y=predict(v,m)
        self.assertTrue(np.all(np.isfinite(y)) and (y>=0).all())
        np.testing.assert_allclose(predict(np.vstack((v,v)),m),np.vstack((y,y)))

    def test_reset(self):
        a=Wide()
        a.count=6
        a.last=np.ones(27)
        a.reset()
        self.assertIsNone(a.last)
        self.assertEqual((a.count,a.uncertainty,a.adaptive_gain),(0,0.,0.))

    def test_failure_anchors(self):
        cases=archive()
        for idx in [469,485,540,562]:
            self.assertFalse(cases[idx]['new']['passed'])
            summary=current(cases[idx])
            self.assertTrue(summary['passed'])
            self.assertEqual(summary['wheel_edge_crossings'],16)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(pair,archive()+list(fresh())))
    publish(args.out,rows)


if __name__=='__main__':
    main()
