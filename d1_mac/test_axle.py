"""Replay the locked D1 controller from rest on archived or unseen braking ramps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import json
import unittest
from unittest.mock import patch
import numpy as np
from .axle_cases import ROOT, SEED, history, independent, measure
from .grip_axle import Axle, choose, model, FEATURES, LIMIT
from .grip_reserve import Reserve,CAP
from .test_reserve import report as base_report


def name(c):
    return f"{c['batch']}-{c['group']}-{c['index']}"


def report(rows):
    data=base_report([dict(index=name(c),previous=c['previous'],current=c['current']) for c in rows])
    for k in ('previous','current'):
        same=[c[k] for c in rows if c['previous']['passed'] and c['current']['passed']]
        for item in ('front_cap_ms','front_near_ms','front_abs_ms','rear_abs_ms','rear_near_ms',
                     'p95_mps','peak_error_mps'):
            if same:data[k][item]=float(np.mean([s[item] for s in same]))
        for item in ('speed_rmse_mps','front_cap_ms','rear_cap_ms','p95_mps','peak_error_mps'):
            data[k]['all_'+item]=float(np.mean([c[k][item] for c in rows]))
        data[k]['any_front_cap']=sum(c[k]['front_cap_ms']>0 for c in rows)
    return data


def write(fname,info):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/fname).write_text(json.dumps(info,separators=(',',':'),allow_nan=False)+'\n')


def save(split,rows):
    groups={'all':report(rows)}
    if split=='archive':groups['last']=report(rows[304:])
    for key in dict.fromkeys(c['batch']+'-'+c['group'] for c in rows):
        groups[key]=report([c for c in rows if c['batch']+'-'+c['group']==key])
    info=dict(reference='80d58be',groups=groups,rows=rows)
    if split=='blind':info.update(seeds=[SEED,SEED+1])
    write(split+'.json',info)
    print(split,[(key,g['previous']['passed'],g['current']['passed']) for key,g in groups.items()],flush=True)


def evaluate(c,exclude=None):
    result,actor=measure(c,Axle,exclude=exclude)
    return dict(c,current=result,mode=actor.axle_mode)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('split',choices=('archive','blind','ablation'))
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    split=a.split
    with ProcessPoolExecutor(a.workers) as pool:
        if split=='ablation':
            subset=json.loads((ROOT/'blind.json').read_text())['rows']
            groups={'full':report(subset)}
            # An ablation only affects the residual after selection. Preserve exact
            # baseline results when the deployed selector does not use it.
            variants={'previous':[r['previous'] for r in subset],'full':[r['current'] for r in subset]}
            enabled=[c for c in subset if c['mode']]
            for key in ('sharing','tracking','posture'):
                changed=iter(pool.map(partial(evaluate,exclude=key),enabled))
                rows=[next(changed) if c['mode'] else c for c in subset]
                assert all(a['mode']==b['mode'] for a,b in zip(rows,subset,strict=True))
                variants['without_'+key]=[r['current'] for r in rows]
                groups['without_'+key]=report(rows)
                print(key,groups['without_'+key]['current']['passed'],flush=True)
            same=[i for i in range(len(subset)) if all(r[i]['passed'] for r in variants.values())]
            fields=('front_cap_ms','rear_cap_ms','front_abs_ms','rear_abs_ms','speed_rmse_mps',
                    'p95_mps','active_steps','peak_pitch_deg','upward_Ns')
            metrics={k:{f:float(np.mean([r[i][f] for i in same])) for f in fields}
                     for k,r in variants.items()}
            write('ablation.json',dict(cases=list(map(name,subset)),groups=groups,enabled=len(enabled),
                                       matched=same,common=metrics))
            return
        cases=json.loads((a.work/(split+'-previous.json')).read_text())
        source=list(history() if split=='archive' else independent())
        for r,c in zip(cases,source,strict=True):
            assert all(r[k]==v for k,v in c.items() if k!='previous')
        rows=[]
        for row in pool.map(evaluate,cases):
            rows.append(row)
            if len(rows)%64==0:print(split,len(rows),flush=True)
        if split=='archive':
            assembled=json.loads((ROOT/'archive.json').read_text())['rows']
            for r,s in zip(rows,assembled,strict=True):
                if r!=s:raise ValueError(('Mismatched training replay',name(r)))
        save(split,rows)


class TestAxle(unittest.TestCase):
    def test_constant_and_unobserved_riser(self):
        base=np.array([0.,0.,5.,0.,0.,0.])
        with patch.object(Reserve,'step',return_value=base):
            for braking,gain in [(0.,1.),(1.,0.)]:
                a=Axle()
                a.braking=braking
                a.coord_gain=gain
                u=a.step([.7,0,0,4.,1.],.4,[],base,(.4,.4),(100.,)*4)
                np.testing.assert_array_equal(u,base)
                self.assertIsNone(a.axle_entry)
                self.assertEqual(a.axle_ticks,0)

    def test_headroom(self):
        # Pure transfer conserves the sum of the requests before clipping.
        w=np.zeros_like(LIMIT)
        w[16]=.8
        a=Axle(weights=w)
        a.support=(100.,100.)
        a.braking=a.coord_gain=1.
        base=np.array([0.,0.,5.,0.,0.,0.])
        with patch.object(Reserve,'step',return_value=base):
            u=a.step([.7,0,0,0.,0.],.7,[],base,(.7,.7),(100.,)*4)
            self.assertGreater(u[5],0.)
            self.assertLess(u[2],5.)
            self.assertAlmostEqual(u[2]+u[5],5.)
            self.assertTrue(np.all(abs(u)<=CAP))
            self.assertEqual(base[2],5.)

    def test_pitch_preview(self):
        w=np.zeros_like(LIMIT)
        w[1]=.12
        a=Axle(weights=w)
        a.support=(100.,100.)
        a.braking=a.coord_gain=1.
        base=np.zeros(6)
        with patch.object(Reserve,'step',return_value=base):
            for gyro in (0.,.6):
                u=a.step([.7,0,0,2.,gyro],.7,[],base,(.7,.7),(100.,)*4)
                self.assertEqual(u[1]>0.,gyro>0.)
            self.assertAlmostEqual(a.axle_entry[4],.44)

    def test_modes(self):
        w,t=model()
        self.assertTrue(np.all(abs(w)<=LIMIT))
        for r in json.loads((ROOT/'guard.json').read_text())['records']:
            if r['entry'] is not None:
                self.assertEqual(len(r['entry']),len(FEATURES))
                self.assertEqual(choose(t,r['entry']),r['mode'])
            else:self.assertEqual(r['mode'],0)

    def test_reset(self):
        a=Axle()
        a.axle_entry=[0.]*len(FEATURES)
        a.axle_mode=1
        a.correction[:]=1
        a.reset()
        self.assertIsNone(a.axle_entry)
        self.assertEqual(a.axle_mode,0)
        np.testing.assert_array_equal(a.correction,0)

    def test_replay(self):
        rows=json.loads((ROOT/'archive.json').read_text())['rows']
        for c in (rows[46],next(r for r in rows if r['mode']),next(r for r in rows if not r['mode'])):
            current=evaluate(c)
            self.assertEqual(c,current)
            if not c['mode']:self.assertEqual(c['current'],c['previous'])
        self.assertTrue(rows[46]['current']['passed'])

if __name__=='__main__':main()
