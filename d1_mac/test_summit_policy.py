"""Keep high stair decisions optical and check physical snapshot equivalence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .balance_policy import Balance, BOUND, check, load, save
from .drive_server import Session, validate
from .fusion_audit import run as rollout
from .fusion_world import course
from .recovery_policy import Recovery
from .summit_train import prefix, run


def grid(prev=.08, step=.08, after=0., confidence=1.):
    return SimpleNamespace(travel=1., support=lambda _: (prev,step,after,confidence,0.))


def decision(actor, terrain, visible):
    return actor.plan(terrain,visible,.1,np.array([.14,.15]),np.ones(2))


class SummitTests(unittest.TestCase):
    def test_checkpoint(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'test.json'
            save(path,load())
            np.testing.assert_array_equal(load(path),load())
        for bad in (BOUND*1.01, BOUND[:-1], np.full_like(BOUND,np.nan)):
            with self.assertRaises(ValueError):
                check(bad)

    def test_ground_confirmation(self):
        for h,terrain in [(.07,grid()),(.08,grid(step=.06)),(.08,grid(confidence=0))]:
            actor=Balance()
            visible=[(.1,h)]
            np.testing.assert_array_equal(decision(actor,terrain,visible),
                                          decision(Recovery(),terrain,visible))
            self.assertFalse(actor.phases)

    def test_exit_and_reset(self):
        actor=Balance(BOUND.copy())
        old=actor.w.copy()
        for terrain,visible,end in [(grid(prev=0.),[(.1,.08)],0.),
                                    (grid(),[(.1,.08),(.4,.08)],0.),
                                    (grid(after=.08),[(.1,.08)],0.),
                                    (grid(),[(.1,.08)],1.)]:
            decision(actor,terrain,visible)
            self.assertAlmostEqual(actor.phases[-1][2],end)
        action=np.array([.2,-.3,5.,.2,-.2,5.])
        before=action.copy()
        body=[.8,0,0,-1.,-.5]
        adjusted=actor.drive(grid(),body,.3,action)
        np.testing.assert_array_equal(action,before)
        np.testing.assert_array_equal(actor.w,old)
        self.assertTrue(np.all(np.abs(adjusted)<=[.25,.40,5.,.25,.40,5.]))
        actor.reset_edges()
        self.assertFalse(actor.phases or actor.events)
        np.testing.assert_array_equal(actor.drive(grid(),body,.3,action),before)

    def test_routes_preserve_controls(self):
        for name,goal in [('fusion_trail',30.9),('fusion_ridge',36.9)]:
            validate(dict(course=name,speed=2.2,session='b'*16))
            session=Session(name)
            self.assertIsInstance(session.recovery,Balance)
            self.assertEqual(session.goal,goal)
            self.assertGreater(session.xmax,goal)
            self.assertEqual(session.width,5.6)
        self.assertIs(type(Session('fusion',balance=False).recovery),Recovery)
        self.assertFalse(Session('flat').balance)

    def test_cached_approach_matches_full_trial(self):
        seed=30211
        source=prefix(seed)
        pose=source.p.d.qpos.copy()
        sample=run(source,load())
        np.testing.assert_array_equal(pose,source.p.d.qpos)
        full=rollout(seed,world=course(seed,rise=.08),balance=True)
        self.assertTrue(full['active_pass'])
        self.assertEqual(sample['full'],full['active_pass'])
        self.assertAlmostEqual(sample['speed'],full['traverse_mps'])
        self.assertEqual(sample['last_ms'],full['risers'][-1]['rear_command_air_ms'])
