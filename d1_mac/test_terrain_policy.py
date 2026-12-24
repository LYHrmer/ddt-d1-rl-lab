"""Controller, replay and training invariants for D1 terrain trials."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import terrain_policy as policy, terrain_train as train
from .curriculum_audit import _template
from .curriculum_rollout import scene
from .drive_server import Session, WEIGHTS, manual_climb
from .efficient_rollout import begin
from .terrain_audit import SEEDS, suites
from .terrain_refine import crossed
from .timing import TimingDriver


class TerrainTests(unittest.TestCase):
    def test_height_interpolation_and_validation(self):
        for h in np.linspace(.055,.12,91):
            weights = policy.basis(h)
            self.assertAlmostEqual(sum(weights),1.)
            self.assertTrue(np.all(weights>=0.))
        np.testing.assert_allclose(policy.basis(.075),[0.,.5,.5],atol=1.e-12)
        with self.assertRaises(ValueError):
            policy.validate(np.zeros(7))
        with self.assertRaises(ValueError):
            policy.validate(np.full(policy.SHAPE,np.nan))

    def test_speed_and_layout_coverage(self):
        batch = list(crossed(np.random.default_rng(27),6))
        for tag in ('60','70','80','uneven'):
            rows = [s for s in batch if s['group']==tag]
            self.assertEqual(sorted(int((r['speed']-.45)*6/.35) for r in rows),list(range(6)))
            self.assertEqual({r['kind'] for r in rows},{'stairs','mixed'})
            self.assertTrue(any(np.ptp(r['gaps'])>.001 for r in rows))
        seeds = [set(s['sensor_seed'] for s in suites()[k][1]())
                 for k in ('confirm','fresh','unseen1','unseen2')]
        self.assertEqual(len(set.union(*seeds)),12*len(seeds))
        self.assertEqual(len(SEEDS),2)

    def test_replay_branches_match_new_rollouts(self):
        m = train.draw(np.random.default_rng(237),'test',.62,.07,noise=1.)
        w = train.initial()
        variants = [w,np.zeros_like(w)]
        shared = train.trial((m,variants))
        world,audit,drive = scene(m)
        with TemporaryDirectory() as folder:
            for i,weights in enumerate(variants):
                path = Path(folder)/f'{i}.npz'
                policy.save(path,weights)
                run = begin(m,audit,template=partial(_template,path),world=world,drive_m=drive)
                self.assertEqual(shared[i],train.measure(run,m,drive))
            original = begin(m,audit,template=partial(_template,policy.BASELINE),
                             world=world,drive_m=drive)
            self.assertEqual(shared[1],train.measure(original,m,drive))

    def test_grade_is_opt_in(self):
        old = TimingDriver(42,policy.BASELINE,d435=True)
        current = TimingDriver(42,WEIGHTS,d435=True)
        self.assertFalse(hasattr(old,'grade'))
        self.assertTrue(hasattr(current,'grade'))
        self.assertIsInstance(current.lift.handover,policy.Traction)

    def test_no_climb_assist_without_optical_evidence(self):
        x = np.array([0.,-.39,4.9,0.,0.,4.9])
        for edges in [[],[(.12,.05)],[(.9,.08)],[(-.5,.07)],[(.3,.3)]]:
            self.assertIs(manual_climb(.6,.4,x,edges),x)
        corrected = manual_climb(.6,.4,x,[(.15,.08)])
        np.testing.assert_allclose(corrected,[0.,-.4,5.,0.,0.,5.])
        self.assertEqual(x[1],-.39)

    def test_manual_default_routes(self):
        for name in ('stairs_60','stairs_70','stairs_80','mixed_60','uneven','slope','slope_inv'):
            with self.subTest(name=name):
                s = Session(name)
                s.command(dict(speed=.60),0.)
                goal = 7.8 if name=='mixed_60' else 7.5 if name.startswith('slope') else 3.5
                for _ in range(round((goal/.6+3)*50)):
                    s.step(.01)
                    if s.p.d.qpos[0]>=goal or s.terminal:
                        break
                self.assertIsNone(s.terminal)
                self.assertGreaterEqual(s.p.d.qpos[0],goal)


if __name__=='__main__':
    unittest.main()
