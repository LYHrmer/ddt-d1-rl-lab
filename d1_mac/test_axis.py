"""Enforce sensor boundaries, sample separation, and the original success criteria."""
import ast
from pathlib import Path
import unittest
from collections import Counter
from .axis_course import SEEDS,courses
from .axis_eval import read,digest,ARMS,describe
from .axis_fit import MODES,SEEDS as TRAINING,BATCH,EPOCHS


class AxisContracts(unittest.TestCase):
    def test_no_simulator_state_on_control_path(self):
        paths='axis_sensor axis_policy axis_motor flux_policy pulse_balance pulse_policy'.split()
        blocked=set('qpos qvel xmat xpos body geom geom_xpos xfrc_applied contact ncon sensordata subtree_com mocap_pos'.split())
        for name in paths+['axis_vision','axis_trial']:
            tree=ast.parse(Path(__file__).with_name(name+'.py').read_text())
            if name in ('axis_trial','axis_vision'):
                target='detect' if name=='axis_vision' else 'control'
                tree=next(node for node in tree.body if getattr(node,'name',None)==target)
            self.assertFalse({n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)} & blocked,name)
        for name in ('axis_sensor','axis_vision','axis_io','axis_policy','flux_policy'):
            text=Path(__file__).with_name(name+'.js').read_text()
            for key in blocked:
                self.assertNotIn('.'+key,text,name)
        self.assertEqual(digest(),read('lock'))

    def test_disjoint_and_reproducible(self):
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        seen=set()
        for name in SEEDS:
            batch=list(courses(name))
            for scene in batch:
                key=tuple((a['x'],a['d'],a['h']) for a in scene['sequence'])
                self.assertNotIn(key,seen)
                seen.add(key)
                if name=='stress':
                    self.assertTrue(all(len(v)==5 for v in scene['motions']))
                else:self.assertTrue(all(len(v)==4 for v in scene['motions']))
            if name not in ('train','dev'):
                self.assertEqual(batch,[r['scene'] for r in read(name)['rows']])

    def test_equal_budget(self):
        training=read('training')
        candidates=read('candidates')
        for mode in MODES:
            pick=max((g for g in candidates if g['mode']==mode),key=lambda g:g['quality'])
            self.assertEqual(read('actor' if mode=='axis' else mode),{k:v for k,v in pick.items() if k!='dev'})
        for seed in TRAINING:
            jobs=[[r for r in training if r['seed']==seed and r['mode']==m] for m in MODES]
            for job in jobs:
                self.assertEqual(len(job),EPOCHS)
                self.assertEqual([j['ids'] for j in job],[j['ids'] for j in jobs[0]])
                self.assertTrue(all(len(j['scores'])==2*BATCH for j in job))

    def test_decisions_and_statistics(self):
        rows=[]
        for split in ('test','stress','brake','regression'):
            result=read(split)
            self.assertEqual(result['lock'],digest())
            if split in ('test','stress'):rows.extend(result['rows'])
            for g in result['rows']:
                if split in ('test','stress'):self.assertEqual(tuple(g['runs']),ARMS)
                for r in g['runs'].values():
                    if r['brake']:
                        self.assertFalse(r['passed'] or r['fast'])
                        if r['brake']['safe']:
                            self.assertGreaterEqual(r['brake']['rest'],.4)
                            self.assertEqual(r['brake']['duration'],2.)
                            self.assertGreater(r['brake']['margin'],0.)
                            self.assertFalse(r['contacts'])
                    if r['fast']:
                        self.assertEqual(r['state'],'finish')
                        self.assertLess(abs(r['end']['y']),.29)
                        self.assertFalse(r['contacts'])
                        for l in r['rails']:
                            self.assertGreater(l['air'],100)
                            self.assertGreater(l['gap'],0)
                            self.assertGreaterEqual(l['speed'],1.8)
                            self.assertTrue(l['airAtCentre'] and l['over'])
            self.assertEqual(result['stats'],describe(result['rows'],split=='brake'))
        self.assertEqual(describe(rows),read('summary')['all'])
        self.assertEqual(Counter(s for _,s in read('history')),dict(finish=72))
