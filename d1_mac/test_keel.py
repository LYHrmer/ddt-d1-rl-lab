"""Keel policy, disjoint splits and post-freeze acceptance invariants."""
import ast
import math
from pathlib import Path
import unittest
from collections import Counter
import numpy as np
from .keel_fit import SEEDS as TRAINING,MODES,BATCH,EPOCHS
from .keel_course import SEEDS,courses
from .keel_eval import read,digest,describe,ARMS,PRIMARY,prior
from .keel_policy import Keel,fit,SIZE
from .keel_trial import PARENT


class KeelControl(unittest.TestCase):
    def test_inputs(self):
        for name in ('keel_sensor','keel_policy'):
            tree=ast.parse(Path(__file__).with_name(name+'.py').read_text())
            keys={node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)}
            self.assertFalse(keys & set('qpos qvel xmat xpos time contact ncon geom geom_xpos xfrc_applied mocap_pos body subtree_com sensordata trajectory spec impulses'.split()))
        for name in ('keel_sensor','keel_policy','keel_io'):
            self.assertNotRegex(Path(__file__).with_name(name+'.js').read_text(),
                r'\b(?:xmat|xpos|qpos|qvel|ncon|mocap_pos|geom_xpos|geom_xmat|contact|mj_[a-zA-Z]+)\b')

    def test_track(self):
        self.assertEqual(fit([(i,2.) for i in range(5)]),(2.,0.,0.))
        track=[(3*i,3.+.16*math.sin(.06*i*2.18)) for i in range(10)]
        first=fit(track)
        delta=fit([(t,x+1.5) for t,x in track])
        np.testing.assert_allclose(delta,np.add(first,[1.5,0,0]),atol=1e-12)
        self.assertGreater(first[1],0.)
        self.assertLess(first[2],0.)

    def test_intervention(self):
        # The second pulse is at the same optical distance. Only the sensed
        # relative motion is different. Neither run gets an obstacle schedule.
        def decision(speed):
            a=Keel(dict(PARENT,keel=[0.]*SIZE),2.1)
            for i in range(2):
                a.tick=1+3*i
                front=2.21+(2.1+speed)*.06*(1-i)
                view=dict(height=.18,depth=.05,distance=front+.025,front=front)
                a.guard(view,i*.126,2.1,0.)
            return a
        approaching,receding=decision(.45),decision(-.45)
        self.assertGreater(approaching.bound,receding.bound)
        self.assertEqual(approaching.reason,'envelope')
        self.assertIsNone(receding.reason)


class KeelResults(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(digest(),read('lock'))
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        identity=set()
        for name in SEEDS:
            batch=list(courses(name))
            for scene in batch:
                key=tuple((e['x'],e['h'],e['d']) for e in scene['sequence'])
                self.assertNotIn(key,identity)
                identity.add(key)
                self.assertEqual(len(scene['drift']),6)
                if name=='stress':
                    self.assertTrue(scene['motions'] and all(len(s)==6 for s in scene['motions']))
                if name in ('train','dev'):
                    self.assertTrue(all(len(s)<6 for s in scene['motions']))
            if name in ('test','stress','brake'):
                self.assertEqual(batch,[r['scene'] for r in read(name)['rows']])

    def test_equal_budget(self):
        log=read('training')
        for seed in TRAINING:
            previous=None
            for m in MODES:
                rows=[v for v in log if v['mode']==m and v['seed']==seed]
                self.assertEqual(len(rows),EPOCHS)
                self.assertTrue(all(len(v['scores'])==2*BATCH for v in rows))
                if previous:self.assertEqual(previous,[v['ids'] for v in rows])
                previous=[v['ids'] for v in rows]
        for m in MODES:
            best=max((v for v in read('candidates') if v['mode']==m),key=lambda g:g['quality'])
            self.assertEqual({k:v for k,v in best.items() if k!='dev'},read('actor' if m=='keel' else m))

    def test_scores(self):
        for split in ('test','stress','regression','brake','old_brake'):
            study=read(split)
            self.assertEqual(study['lock'],digest())
            self.assertEqual(study['stats'],describe(study['rows'],split.endswith('brake')))
            for g in study['rows']:
                if split in ('test','stress'):
                    self.assertEqual(tuple(g['runs']),ARMS)
                    for event in g['runs']['shared']['actions']:
                        self.assertEqual(event.get('maxSplit',0),0.)
                for r in g['runs'].values():
                    if r['brake']:
                        self.assertFalse(r['fast'] or r['passed'])
                        b=r['brake']
                        if b['safe']:
                            self.assertFalse(r['contacts'])
                            self.assertEqual((r['state'],b['duration']),('veto',2.))
                            self.assertGreaterEqual(b['rest'],.4)
                            self.assertGreater(b['margin'],0.)
                    if r['fast']:
                        self.assertTrue(r['passed'] and not r['contacts'])
                        self.assertLess(abs(r['end']['y']),.29)
                        self.assertEqual(len(r['rails']),len(g['scene']['sequence']))
                        for rail in r['rails']:
                            self.assertTrue(rail['over'] and rail['airAtCentre'])
                            self.assertGreaterEqual(rail['speed'],1.8)
                            self.assertGreater(rail['air'],100)
                            self.assertGreater(rail['gap'],0.)
        self.assertEqual([g['runs']['axis'] for g in prior.read('brake')['rows']],
                         [g['runs']['axis'] for g in read('old_brake')['rows']])
        self.assertEqual(Counter(v for _,v in read('history')),dict(finish=72))
        for m in PRIMARY:self.assertIn('holm',read('summary')['all'][m])

    def test_held_stops_and_audit(self):
        hold=read('hold')
        self.assertEqual(hold['lock'],digest())
        for split in ('brake','old_brake'):
            for r,g in zip(hold[split],read(split)['rows'],strict=True):
                b=g['runs']['keel']['brake']
                self.assertEqual(r['extended'],bool(b and b['safe']))
                if r['held']:
                    self.assertEqual(r['seconds'],6.)
                    self.assertGreater(r['minGap'],0.)
                    self.assertGreaterEqual(r['rest'],4.4)
        audit=read('audit')
        self.assertEqual(audit['lock'],digest())
        rows=read('test')['rows']+read('stress')['rows']
        for r,g in zip(audit['rows'],rows,strict=True):
            k=g['runs']['keel']
            self.assertEqual(r['name'],g['scene']['name'])
            self.assertEqual(r['samples'],100+round(500*k['end']['t']))
            np.testing.assert_allclose(r['rmse'][1][:3],k['rmse'][:3],atol=1.e-12)
