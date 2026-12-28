"""Checks on the controls, the paired returns, sampling and the native driver."""
from copy import deepcopy
import json
import unittest
import numpy as np
from .drive_server import Session
from .grip_split_value import (ROOT,HEADS,FEATURES,POSE,DRIVE,SplitValue,BalancedValue,
                               model,balanced_model,validate)
from .split_value_samples import collect,scenarios,HORIZON
from .split_value_targets import effects,GAP
from .train_split_value import replay_weights


class TestSplitLearning(unittest.TestCase):
    def test_factorial_contrasts(self):
        # Posture and propulsion labels depend on different outcomes.
        def metric(p,d):
            return dict(tilt=.17*p,rate=0.,peak=0.,rmse=.16*d,debt=0.,reverse=0.,failed=False)
        row=dict(arms=[metric(2,1),metric(1,1),metric(2,2),metric(1,2)])
        gain,interaction=effects(row)
        np.testing.assert_allclose(gain,[1.,-1.])
        np.testing.assert_allclose(interaction,[0.,0.])
        row['arms'][3]=metric(3,2)
        gain,interaction=effects(row)
        np.testing.assert_allclose(gain,[0.,-1.])
        np.testing.assert_allclose(interaction,[-2.,0.])

    def test_priorities(self):
        y=np.array([-.20,-.015,.08,.12,.24])
        np.testing.assert_array_equal(replay_weights(y,True,False),[4,1,1,4,4])
        w=replay_weights(y,True,True)
        self.assertAlmostEqual(float((w*np.tanh(y/GAP)).sum()),0.)
        self.assertTrue((w>0).all())

    def test_reproduce_one_trajectory(self):
        t=collect(next(scenarios('archive')))
        saved=json.loads((ROOT/'contrasts.json').read_text())['rows'][0]
        self.assertEqual(saved['name'],t['case']['name'])
        self.assertTrue(t['rows'])
        for p,r in zip(saved['points'],t['rows'],strict=True):
            self.assertEqual(p[0],r['tick'])
            self.assertEqual(len(r['obs']),len(FEATURES))
            self.assertTrue(all(m['ticks']==HORIZON or m['failed'] for m in r['arms']))
            np.testing.assert_allclose(p[1:],np.concatenate(effects(r)),atol=1.e-8)

    def test_disjoint_channels(self):
        self.assertEqual(sorted(POSE+DRIVE),list(range(6)))
        self.assertEqual(model()['heads']['pose'],balanced_model()['heads']['pose'])
        self.assertNotEqual(model()['heads']['drive'],balanced_model()['heads']['drive'])
        for h in HEADS:
            d=deepcopy(model())
            d['heads'][h][0]=[len(FEATURES),0.,0.,1.]
            with self.assertRaises(ValueError):validate(d)
            d=deepcopy(model())
            d['heads'][h][0]=float('nan')
            with self.assertRaises(ValueError):validate(d)

    def test_drive_reset(self):
        for kind,actor in [('split-value',SplitValue),('balanced-value',BalancedValue)]:
            s=Session('stairs_80',stair_policy=kind)
            self.assertIsInstance(s.grip,actor)
            for i in range(370):
                t=i*.02
                s.command(dict(speed=max(.48,min(.75,.75-(t-2.1)*.23))),t)
                s.step(t)
                if s.grip.decisions:break
            data=s.snapshot()['recoveryControl']
            self.assertTrue(data['deciding'])
            self.assertEqual(len(data['values']),2)
            self.assertTrue(all(abs(v)<=1. for v in data['values']))
            self.assertTrue(all(c in (0.,1.) for c in data['choice']))
            json.dumps(data,allow_nan=False)
            s.command(dict(speed=-.1),t+.02)
            s.step(t+.02)
            self.assertEqual(s.grip.mix,(0.,0.))
            self.assertEqual(s.grip.advantages,(0.,0.))
            self.assertFalse(s.grip.in_recovery)
            np.testing.assert_array_equal(s.grip.phase_filter,0.)

    def test_training_distribution(self):
        d=json.loads((ROOT/'directions.json').read_text())
        for h in HEADS:
            v=d['summary']
            self.assertGreater(v['train'][h]['high'],v['regular'][h]['high'])
            self.assertGreater(v['train'][h]['weight_fraction'],v['train'][h]['high']/v['train']['decisions'])
        self.assertEqual(d['summary']['blind']['trajectories'],192)

    def test_examples_and_decisions(self):
        from .grip_split_value import balanced_signatures
        from .split_value_targets import scores
        data=json.loads((ROOT/'examples.json').read_text())
        confirm=json.loads((ROOT/'confirmation_directions.json').read_text())
        self.assertEqual(data['weights'],balanced_signatures())
        self.assertEqual(data['gap'],GAP)
        self.assertEqual(data['threshold'],[balanced_model()['threshold'][h] for h in HEADS])
        test=[]
        for r in data['rows']:
            self.assertEqual(len(r['arms']),4)
            for a in r['arms']:
                np.testing.assert_allclose(a['scores'],scores(a))
            np.testing.assert_allclose([r['delta'],r['interaction']],effects(r))
            self.assertEqual(r['terminal'],len({a['failed'] for a in r['arms']})==2)
            if r['source']=='confirmation':test.append(r)
            else:self.assertTrue(r['terminal'])
        for i,h in enumerate(HEADS):
            strong=[r for r in test if abs(r['delta'][i])>=GAP]
            stats=confirm['balanced'][h]['high']
            self.assertEqual(len(strong),stats['n'])
            self.assertEqual(sum((r['delta'][i]>0)==(r['values'][i]>0) for r in strong),stats['correct'])

    def test_independent_switches(self):
        g=SplitValue(value_policy=dict(heads={'pose':[.30],'drive':[-.50]},
                                       threshold={'pose':.25,'drive':.00}))
        self.assertEqual(g.choose_channels([0.]*len(FEATURES)),(1.,0.))
        g.value_policy['heads']={'pose':[.25],'drive':[.04]}
        self.assertEqual(g.choose_channels([0.]*len(FEATURES)),(0.,1.))
        self.assertEqual((g.decisions,g.pose_changes,g.drive_changes),(2,1,1))
