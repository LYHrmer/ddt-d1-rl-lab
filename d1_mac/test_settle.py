"""Paired from-rest checks for recovery duration and load after release."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import unittest
import numpy as np

from .grip_settle import Settle,model,signatures
from .settle_cases import ROOT,archive,GUARDS,audit,independent,SEED,KEYS
from .test_margin import report
from .test_phase import comparison
from .phase_diagnostics import compare
from .select_phase import save


def run(c,disable=None):
    result,e=audit(c,Settle,disable=disable)
    return dict(c,current=result,after=e)


def aggregate(events):
    total={k:sum(e[k] for e in events) for k in ('entered','exits','reentries','forced','rapid',
        'active','frames','transitions','unloaded','total_jump','changes','checks')}
    total['recovery_ms']=20*total['active']/max(1,total['entered'])
    total['jump']=total['total_jump']/max(1,total['transitions'])
    total['no_load_fraction']=total['unloaded']/max(1,total['frames'])
    total['rapid_fraction']=total['rapid']/max(1,total['exits'])
    total['exit_trials']=sum(e['exits']>0 for e in events)
    return total


def summary(rows):
    s=report(rows)
    for k in ('before','after'):
        s[k]=aggregate([r[k] for r in rows])
    same=[r for r in rows if r['previous']['passed'] and r['current']['passed']
          and r['before']['transitions'] and r['after']['transitions']]
    s['post_matched']=len(same)
    if same:
        for k in ('before','after'):
            s[k]['common_jump']=float(np.mean([r[k]['total_jump']/r[k]['transitions'] for r in same]))
    return s


def ablate(pool):
    data=json.loads((ROOT/'blind.json').read_text())
    assert data['weights']==signatures()
    rows=data['rows']
    outputs={}
    for key in ('timing','landing','action'):
        reports=[]
        for r,v in zip(rows,pool.map(partial(run,disable=key),rows),strict=True):
            r[key]=v['current']
            reports.append(dict(name=r['name'],current=v['current'],after=v['after']))
        outputs[key]=dict(events=aggregate([r['after'] for r in reports]),rows=reports)
        print(key,sum(r[key]['passed'] for r in rows),flush=True)
    arms=('previous','current','timing','landing','action')
    save(ROOT/'ablation.json',dict(weights=signatures(),variants=outputs,summary=comparison(rows,arms)))


def execute(a):
    fingerprint=signatures()
    model()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.split=='ablation':return ablate(pool)
        blind=a.split=='blind'
        old=json.loads((a.work/('independent.json' if blind else 'development.json')).read_text())
        src=list(independent()) if blind else list(archive().values())
        for c,r in zip(src,old,strict=True):
            assert all(c[k]==r[k] for k in (*KEYS,'name'))
        if not blind:
            targets=[k for k,c in archive().items() if c['loss']]
            lookup={r['name']:r for r in old}
            old=[lookup[k] for k in targets+GUARDS]
        rows=list(pool.map(run,old))
        groups={'all':summary(rows)}
        if blind:
            for family in ('fresh','moving'):
                groups[family]=summary([r for r in rows if r['group']==family])
            groups['all']['ci']=compare(rows,'previous')
        else:
            groups['losses']=summary(rows[:len(targets)])
            groups['guards']=summary(rows[len(targets):])
        assert fingerprint==signatures()
        info=dict(reference='9422ef8',weights=fingerprint,groups=groups,rows=rows)
        if blind:info['seeds']=[SEED,SEED+1]
        save(ROOT/(a.split+'.json'),info)
        print(a.split,{k:(v['previous']['passed'],v['current']['passed'],v['current']['active4'])
                       for k,v in groups.items()},flush=True)


class DurationTests(unittest.TestCase):
    def test_pairs(self):
        for f in ('focus','blind'):
            d=json.loads((ROOT/(f+'.json')).read_text())
            self.assertEqual(d['weights'],signatures())
            self.assertEqual(d['groups']['all'],summary(d['rows'])|({'ci':compare(d['rows'],'previous')} if f=='blind' else {}))
            for c in d['rows']:
                a=c['after']
                self.assertLessEqual(a['exits']+a['forced'],a['entered'])
                self.assertLessEqual(a['rapid'],a['exits'])
                self.assertLessEqual(a['frames'],8*a['exits'])
                self.assertLessEqual(a['changes'],a['checks'])

    def test_hard_coverage(self):
        data=json.loads((ROOT/'training.json').read_text())
        used={k for e in data['epochs'] for k in e['names']}
        self.assertEqual(len(data['hard']),15)
        self.assertTrue(set(data['hard'])<=used)
        self.assertEqual(len(list(independent())),192)

    def test_release(self):
        a=Settle()
        a.sw=model()
        a.settle_age=6
        a.contact_phase=(1.,0.)
        a.coord_gain=1.
        a.share=.25
        for j in range(9):
            a.phase_filter.fill(0.)
            a.shape_response(False,np.zeros(6),None,-.12,.31,.11)
            self.assertEqual(a.settle_release,j<8)
            np.testing.assert_array_equal(a.phase_filter[3:],0.)
        np.testing.assert_array_equal(a.phase_filter,0.)
        a.reset()
        self.assertFalse(a.settle_release)
        self.assertEqual(a.settle_ready,0.)

    def test_ablation(self):
        d=json.loads((ROOT/'ablation.json').read_text())
        self.assertEqual(d['weights'],signatures())
        for k,v in d['variants'].items():
            self.assertEqual(len(v['rows']),192)
            self.assertEqual(v['events'],aggregate([r['after'] for r in v['rows']]))

    def test_risk_can_override_reentry_cost(self):
        a=Settle()
        a.after_exit=0
        a.contact_phase=(.5,.5)
        a.slip_pair=(0.,0.)
        a.share=.5
        a.instability=0.
        self.assertLess(a.duration_score(.01,None,0.,0.,0.),0.)
        a.instability=1.
        self.assertGreater(a.duration_score(-.01,None,0.,0.,0.),0.)

    def test_manual_handoff(self):
        from .drive_server import Session
        s=Session('stairs_80',stair_policy='settle')
        self.assertIsInstance(s.grip,Settle)
        for i in range(370):
            t=i*.02
            s.command(dict(speed=max(.48,min(.75,.75-(t-2.1)*.23))),t)
            s.step(t)
            if s.grip.in_recovery:break
        self.assertTrue(s.snapshot()['recoveryControl']['active'])
        s.command(dict(speed=-.10),t+.02)
        s.step(t+.02)
        state=s.snapshot()['recoveryControl']
        self.assertFalse(state['valid'] or state['landing'] or state['active'])
        self.assertEqual(state['ready'],0.)
        np.testing.assert_array_equal(s.grip.phase_filter,0.)

    def test_paired_first_release(self):
        from .settle_diagnostics import diagnostics
        data=json.loads((ROOT/'diagnostics.json').read_text())
        rows=json.loads((ROOT/'blind.json').read_text())['rows']
        self.assertEqual(data['weights'],signatures())
        self.assertEqual([(r['name'],r['tick']) for r in data['rows']],
                         [(r['name'],r['after']['release_ticks'][0]) for r in rows if r['after']['exits']])
        for c in data['rows']:
            self.assertEqual(c['full'][0],c['without'][0])
        self.assertEqual(data['metrics'],diagnostics(rows,data['rows']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('split',choices=('focus','blind','ablation'))
    p.add_argument('--workers',type=int,default=4)
    execute(p.parse_args())
