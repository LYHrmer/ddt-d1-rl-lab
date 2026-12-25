"""Paired d90ff48/Joint trial from rest, including identical active risers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import unittest

import numpy as np

from .grip_brake import Transfer
from .grip_joint import Joint, ROOT, LIMIT, load, selector, enabled
from .grip_joint_train import archive, road
from .grip_train import run, samples

SEED=521328


def fresh():
    rng=np.random.default_rng(SEED)
    for i,d in enumerate(samples(rng,128)):
        yield dict(group='novel',index='novel'+str(i),domain=d,
                   command=.45+.35*(i+rng.random())/128)
    # Concentrate the surface-change audit on speeds where new actions are possible.
    for i,d in enumerate(samples(rng,48)):
        d.update(mu=rng.uniform(.70,.92),low=rng.uniform(.35,.45),offset=rng.uniform(-.15,.15),
                 mode='smooth' if i%2==0 else 'patch')
        yield dict(group='variable',index='variable'+str(i),domain=d,
                   command=.45+.15*(i+rng.random())/48)


def trial(case,controller):
    d=case['domain']
    agent=controller()
    r=run((d,case['command'],True,False),controller=lambda _:agent,road=road(d),
          audit=True,stage_detail=True)
    r['handoffs']=getattr(agent,'handoffs',0)
    return r


def pair(case):
    old=trial(case,Transfer)
    if 'current' in case and any(case['current'][k]!=v for k,v in old.items() if k in case['current']):
        raise ValueError('Changed d90ff48 release metric',case['index'])
    return record(case,old,trial(case,Joint))


def record(case,old,new):
    return dict(index=case['index'],group=case['group'],domain=case['domain'],
                command=case['command'],previous=old,current=new)


def summary(rows):
    names=('previous','current')
    matched=[r for r in rows if all(r[k]['passed'] for k in names)]
    both=[(r,i) for r in matched for i in range(4)
          if all(r[k]['stages'][i]['active'] for k in names)]
    data=dict(n=len(rows),matched=len(matched),shared_active=len(both),
              fixed=[r['index'] for r in rows if not r['previous']['passed'] and r['current']['passed']],
              lost=[r['index'] for r in rows if r['previous']['passed'] and not r['current']['passed']],
              remaining=[r['index'] for r in rows if not r['current']['passed']])
    for k in names:
        successes=[r[k] for r in rows if r[k]['passed']]
        sample=[r[k] for r in matched]
        active=[s for v in sample for s in v['stages'] if s['active']]
        out=dict(passed=len(successes),active=sum(v['active_steps'] for v in successes),
                 active4=sum(v['active_steps']==4 for v in successes),matched_active=len(active))
        if matched:
            for m in ('upward_Ns','front_Ns','speed_rmse_mps','peak_pitch_deg','batteryJ'):
                out[m]=float(np.mean([v[m] for v in sample]))
        if active:
            out['active_mean_Ns']=float(np.mean([s['upward_Ns'] for s in active]))
        if both:
            out['shared_active_Ns']=float(np.mean([r[k]['stages'][i]['upward_Ns'] for r,i in both]))
        data[k]=out
    return data


def publish(out,rows):
    groups={'retained':rows[:597],'old_wide':rows[597:725],'old_moving':rows[725:773],
            'old_steady':rows[773:821],'hard':[r for r in rows[:821] if not r['previous']['passed']],
            'history':rows[:821],'novel':rows[821:949],'variable':rows[949:]}
    if [len(v) for v in groups.values()]!=[597,128,48,48,20,821,128,48]:
        raise ValueError('Incomplete native trial groups')
    groups['held']=rows[821:]
    stats={name:summary(v) for name,v in groups.items()}
    data=dict(baseline='d90ff48',seed=SEED,summary=stats,history=rows[:821],held=rows[821:])
    out.mkdir(exist_ok=True,parents=True)
    (out/'evaluation.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    for name,s in stats.items():
        print(name,s['previous']['passed'],s['current']['passed'],s['n'],s['remaining'])


class TestHandoff(unittest.TestCase):
    def test_model(self):
        self.assertTrue(np.isfinite(load()).all())
        self.assertTrue((np.abs(load())<=LIMIT).all())
        self.assertFalse(load().flags.writeable)

    def test_reset(self):
        a=Joint()
        a.handoffs=3
        a.joint_gain=.4
        a.base_delta=np.zeros(6)
        a.reset()
        self.assertEqual((a.joint_gain,a.handoffs,a.base_delta,a.use_joint),(0.,0,None,None))

    def test_selection(self):
        recorded=json.loads((ROOT/'candidate.json').read_text())
        cases=archive()
        self.assertEqual(len(recorded),272)
        for r in recorded:
            old=cases[r['row']]['current']['passed']
            updated=r['candidate']['passed']
            chosen=enabled(selector(),r['features'])
            self.assertTrue(updated if chosen else old)

    def test_cases_from_rest(self):
        rows=json.loads((ROOT/'evaluation.json').read_text())['history']
        for i in [497,751]:
            with self.subTest(case=i):
                self.assertEqual(trial(rows[i],Joint),rows[i]['current'])
                self.assertTrue(rows[i]['current']['passed'])

    def test_retention(self):
        c=next(f for f in archive() if f['command']>.62)
        self.assertEqual(trial(c,Transfer),trial(c,Joint))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(pair,archive()+list(fresh())))
    publish(args.out,rows)


if __name__=='__main__':
    main()
