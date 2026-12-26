"""Replay the locked D1 controller from rest on archived or unseen braking ramps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import json
import unittest
from unittest.mock import patch
import numpy as np
from .margin_cases import ROOT, SEED, history, independent, measure
from .grip_margin import Margin, choose, model, FEATURES, LIMIT, transfer
from .grip_axle import Axle
from .grip_reserve import CAP
from .test_axle import report as base_report, name


def report(rows):
    data=base_report(rows)
    for k in ('previous','current'):
        same=[c[k] for c in rows if c['previous']['passed'] and c['current']['passed']]
        fields=('front_neg_ms','rear_neg_ms','front_neg_near_ms','rear_neg_near_ms',
                'front_gap','rear_gap','frames')
        if same:
            for item in fields:
                data[k][item]=float(np.mean([s[item] for s in same]))
        for item in ('front_neg_ms','rear_neg_ms','front_abs_ms','rear_abs_ms'):
            data[k]['all_'+item]=float(np.mean([c[k][item] for c in rows]))
    return data


def write(fname,info):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/fname).write_text(json.dumps(info,separators=(',',':'),allow_nan=False)+'\n')


def save(split,rows):
    groups={'all':report(rows)}
    if split=='archive':groups['last']=report(rows[496:])
    for key in dict.fromkeys(c['batch']+'-'+c['group'] for c in rows):
        groups[key]=report([c for c in rows if c['batch']+'-'+c['group']==key])
    info=dict(reference='7ccd2de',groups=groups,rows=rows)
    if split=='blind':info.update(seeds=[SEED,SEED+1])
    write(split+'.json',info)
    print(split,[(key,g['previous']['passed'],g['current']['passed']) for key,g in groups.items()],flush=True)


def evaluate(c,exclude=None):
    result,actor=measure(c,Margin,omit=exclude)
    return dict(c,current=result,mode=actor.margin_mode)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('split',choices=('archive','blind','ablation','combined'))
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    split=a.split
    with ProcessPoolExecutor(a.workers) as pool:
        if split in ('ablation','combined'):
            subset=json.loads((ROOT/'blind.json').read_text())['rows']
            if split=='combined':
                from hashlib import sha256
                extra=json.loads((ROOT/'replication.json').read_text())
                assert extra['policy_sha256']==sha256((ROOT/'policy.json').read_bytes()).hexdigest()
                subset+=extra['rows']
                assert len({json.dumps(r['domain'],sort_keys=True) for r in subset})==len(subset)
            groups={'full':report(subset)}
            # An ablation only affects the residual after selection. Preserve exact
            # baseline results when the deployed selector does not use it.
            variants={'previous':[r['previous'] for r in subset],'full':[r['current'] for r in subset]}
            enabled=[c for c in subset if c['mode']]
            for key in ('sharing','tracking','legs'):
                changed=iter(pool.map(partial(evaluate,exclude=key),enabled))
                rows=[next(changed) if c['mode'] else c for c in subset]
                assert all(a['mode']==b['mode'] for a,b in zip(rows,subset,strict=True))
                variants['without_'+key]=[r['current'] for r in rows]
                groups['without_'+key]=report(rows)
                print(key,groups['without_'+key]['current']['passed'],flush=True)
            same=[i for i in range(len(subset)) if all(r[i]['passed'] for r in variants.values())]
            fields=('front_cap_ms','rear_cap_ms','front_neg_ms','rear_neg_ms','speed_rmse_mps',
                    'p95_mps','active_steps','peak_pitch_deg','upward_Ns')
            metrics={k:{f:float(np.mean([r[i][f] for i in same])) for f in fields}
                     for k,r in variants.items()}
            by_road={k:report([c for c in subset if c['group']==k]) for k in ('fresh','moving')}
            write(split+'.json',dict(by_road=by_road,cases=list(map(name,subset)),groups=groups,enabled=len(enabled),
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


class TestMargin(unittest.TestCase):
    def test_interactive_selection(self):
        from .drive_server import Hub,WEIGHTS
        for params,expected in (({},Axle),({'stair_policy':'margin'},Margin),({'stair_policy':'margin-wheel'},Margin)):
            hub=Hub(WEIGHTS,**params)
            token='a'*16
            hub.dispatch(dict(course='stairs_80',session=token,speed=.62))
            self.assertIs(type(hub.sessions[token].grip),expected)
            if expected==Margin:
                omit='legs' if params['stair_policy']=='margin-wheel' else None
                self.assertEqual(hub.sessions[token].grip.margin_omit,omit)

    def test_signed_transfer(self):
        w=np.ones_like(LIMIT)
        for sign in (1.,-1.):
            for b in (-.95,0.,.95):
                x=4.9*sign
                self.assertGreater(sign*transfer(x,0.,w,b),0.)
                self.assertLess(sign*transfer(0.,x,w,b),0.)
                self.assertAlmostEqual(transfer(x,5.*sign,w,b),0.,delta=.11)
                self.assertAlmostEqual(transfer(x,-x,w,b),-transfer(-x,x,w,b))
        for f in np.linspace(-5,5,11):
            for r in np.linspace(-5,5,11):
                m=transfer(f,r,w,.7)
                self.assertLessEqual(max(abs(f-m),abs(r+m)),5.)
                self.assertAlmostEqual((f-m)+(r+m),f+r)

    def test_ramp_reset_and_clip(self):
        base=np.array([.23,.37,-5.,0.,0.,0.])
        a=Margin(weights=LIMIT.copy())
        with patch.object(Axle,'step',return_value=base):
            for b,g in ((0.,1.),(1.,0.),(1.,1.),(0.,1.)):
                a.braking=b
                a.coord_gain=g
                u=a.step([.7,.5,0,-3.,-.4],.4,[],base,(.4,.4),(100.,)*4)
                if b*g:
                    self.assertIsNotNone(a.margin_entry)
                    self.assertTrue(np.all(abs(u)<=CAP))
                    self.assertNotEqual(u[5],base[5])
                else:np.testing.assert_array_equal(u,base)
            a.reset()
            self.assertIsNone(a.margin_entry)
            self.assertFalse(a.margin_active)
            self.assertEqual(a.filtered,0.)

    def test_tree_and_signed_logs(self):
        w,t=model()
        self.assertTrue(np.all(abs(w)<=LIMIT))
        rows=json.loads((ROOT/'archive.json').read_text())['rows']
        records=json.loads((ROOT/'guard.json').read_text())['records']
        for c,r in zip(rows,records,strict=True):
            self.assertEqual(name(c),r['case'])
            mode=choose(t,r['entry']) if r['entry'] is not None else 0
            self.assertEqual(mode,c['mode'])
            if mode==0:self.assertEqual(c['current'],c['previous'])
            for side in ('front','rear'):
                x=c['current']
                self.assertEqual(x[side+'_abs_ms'],x[side+'_cap_ms']+x[side+'_neg_ms'])
        for i in (454,460,46):
            self.assertEqual(evaluate(rows[i]),rows[i])


if __name__=='__main__':main()
