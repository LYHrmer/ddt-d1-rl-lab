"""Mechanics, paired training data, policy integrity, and evaluation consistency."""
import json
import unittest
from copy import deepcopy

import numpy as np

from .conditional_actions import GAINS, ROOT, PREVIOUS
from .conditional_diagnostics import stats
from .conditional_eval import check, summary, trial, references, comparison
from .conditional_samples import cases, collect
from .drive_server import Session
from .grip_conditional import Conditional, model, policy, rank_drive, validate, signatures
from .grip_split_value import FEATURES, balanced_signatures
from .train_conditional import targets, DEFAULT, inspect


def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())


class Mechanisms(unittest.TestCase):
    def test_crossed_actions(self):
        obs = np.zeros(len(FEATURES))
        q = np.asarray([[.05,.1,.6,-.6],[.05,.1,-.8,.8]])
        for p,a in enumerate([2,3]):
            self.assertEqual(rank_drive(q,p,obs,DEFAULT)[0],a)
            self.assertIn(rank_drive(q,p,obs,DEFAULT,'symmetric')[0],[0,1])
        self.assertEqual(rank_drive(q,0,obs,DEFAULT,'marginal'),
                         rank_drive(q,1,obs,DEFAULT,'marginal'))
        self.assertEqual([sum(t) for t in GAINS[1:]],[2.]*3)

    def test_drive_labels_do_not_leak_across_pose(self):
        def arm(rate):
            return dict(tilt=.12,peak=.13,rate=.4,rmse=rate,reverse=0.,
                        debt=.005,edge=.1,failed=False)
        arms = [arm(v) for v in (.1,.12,.07,.15,.1,.12,.15,.07)]
        a,_,_,flip,_ = targets(arms)
        self.assertTrue(flip)
        self.assertEqual([int(v.argmax()) for v in a[1:].reshape(2,4)],[2,3])
        arms[7]['failed'] = True
        b,weight,terminal,_,_ = targets(arms)
        self.assertTrue(terminal)
        self.assertGreater(weight,5)
        np.testing.assert_array_equal(a[1:5],b[1:5])
        self.assertLess(b[8],b[5])

    def test_distinct_domains(self):
        seen = set()
        for split in ('archive','near','extra','validation','blind'):
            for r in cases(split):
                key = json.dumps(r['domain'],sort_keys=True)
                self.assertNotIn(key,seen)
                seen.add(key)
        self.assertEqual(len(seen),659)

    def test_fork_against_prior(self):
        c = next(cases('archive'))
        self.assertEqual(c['name'],'CV64')
        r = next(r for r in collect(c)['rows'] if r['tick']==239)
        old = json.loads((PREVIOUS/'examples.json').read_text())
        original = next(x for x in old['rows'] if x['name']=='CV64' and x['tick']==239)
        for a,k in zip(original['arms'],(0,4,1,5),strict=True):
            for f,v in a.items():
                if f!='scores':
                    self.assertAlmostEqual(r['arms'][k][f],v,places=8)
        self.assertEqual([i for i,m in enumerate(r['arms']) if m['failed']],[5,7])
        self.assertTrue(all(m['edge']>=0 for m in r['arms']))


class Frozen(unittest.TestCase):
    def test_weights(self):
        d = model()
        for k,v in [('base',{}),('period',1),('forest',[[1.,0.,2.]]),('weights',[float('nan')]*7)]:
            with self.assertRaises(ValueError):
                validate(dict(d,**{k:v}))
        broken = deepcopy(d)
        broken['forest'][0][0] = len(FEATURES)
        with self.assertRaises(ValueError):
            validate(broken)
        report = load('training')
        self.assertEqual(d['weights'],report['validation'][report['selected']]['weights'])
        cv = report['cv64']
        row = {k:cv[k] for k in ('tick','obs','arms')}
        self.assertEqual(inspect(row,d['weights'],d['forest']),cv)
        p,k,_,_ = policy(cv['obs'],d['weights'],d['forest'])
        self.assertFalse(cv['arms'][4*p+k]['failed'])

    def test_hud_reset(self):
        s = Session('stairs_80',stair_policy='conditional')
        self.assertIsInstance(s.grip,Conditional)
        for i in range(370):
            t=i*.02
            s.command(dict(speed=max(.48,min(.75,.75-(t-2.1)*.23))),t)
            s.step(t)
            if s.grip.decision is not None:
                break
        a = s.snapshot()['recoveryControl']
        self.assertTrue(a['deciding'])
        self.assertEqual(s.grip.allocation,a['allocation'])
        json.dumps(a,allow_nan=False)
        s.command(dict(speed=-.1),t+.02)
        s.step(t+.02)
        self.assertFalse(s.grip.in_recovery)
        self.assertEqual(s.grip.mode,0)
        self.assertEqual(s.grip.mix,(0.,0.))
        self.assertEqual(s.grip.advantages,(0.,0.))

    def test_ablation_flags(self):
        uncalibrated = Session('stairs_80',stair_policy='conditional-raw').grip
        self.assertIsInstance(uncalibrated,Conditional)
        np.testing.assert_array_equal(uncalibrated.params,load('training')['validation'][0]['weights'])
        for setting in ('symmetric','marginal'):
            c = Conditional(disable=setting)
            c.reset()
            self.assertEqual(c.disabled_choice,setting)
            self.assertIsNone(c.disable)  # inherited contact controller unchanged


class Reports(unittest.TestCase):
    def test_eval(self):
        for key in ('archive','blind'):
            d = load(key)
            self.assertEqual(d['reference'],balanced_signatures())
            self.assertEqual(d['weights'],signatures())
            check(d['rows'],key)
            self.assertEqual(summary(d['rows'],key=='blind'),d['groups'])
        cv = next(cases('archive'))
        self.assertEqual(trial(references(cv)),load('archive')['rows'][0])
        n = load('neighbours')
        self.assertEqual(n['weights'],signatures())
        self.assertEqual(len(n['rows']),24)
        self.assertEqual(n['summary'],summary(n['rows'],False)['all'])

    def test_ablation(self):
        d = load('ablation')
        self.assertEqual(d['weights'],signatures())
        for original,r in zip(load('blind')['rows'],d['rows'],strict=True):
            self.assertEqual((r['name'],r['current']),(original['name'],original['current']))
            self.assertFalse(any(sum(row[2:]) for row in r['symmetric_decisions']))
        for mode in ('marginal','symmetric'):
            self.assertTrue(any(r[mode]!=r['current'] for r in d['rows']))
        cal = load('calibration')
        self.assertEqual(cal['weights'],signatures())
        self.assertEqual(cal['common'],comparison(cal['rows'],('previous','current','uncalibrated')))
        self.assertEqual(d['common'],comparison(d['rows'],('current','marginal','symmetric')))
        m = load('diagnostics')
        self.assertEqual(m['weights'],signatures())
        self.assertEqual(m['groups']['all'],stats(m['rows']))
        self.assertEqual(m['stats']['points'],len(m['rows']))
        self.assertEqual(m['groups']['reversal'],stats([r for r in m['rows'] if r['flip']]))
        self.assertEqual(m['groups']['terminal'],stats([r for r in m['rows'] if r['mixed']]))
