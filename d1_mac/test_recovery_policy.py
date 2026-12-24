"""Guard the optical action boundary, old pilot and shared-prefix training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .drive_server import Session,validate,world_for
from .recovery_policy import Recovery,load,save,N,validate as validate_weights
from .recovery_train import approach,fork,step
from .fusion_world import course


class RecoveryTests(unittest.TestCase):
    def test_checkpoint_and_bounds(self):
        a,t=load()
        self.assertEqual(t.shape,(2,N))
        with TemporaryDirectory() as folder:
            p=Path(folder)/'sample.json'
            save(p,a,t)
            for x,y in zip(load(p),(a,t),strict=True):
                np.testing.assert_array_equal(x,y)
            bad=p.with_name('bad.json')
            r=json.loads(p.read_text())
            r['version']='unknown'
            bad.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                load(bad)
        for invalid in [np.full_like(t,np.nan),np.ones_like(t)*100,t[:1]]:
            with self.assertRaises(ValueError):
                validate_weights(a,invalid)

    def test_optical_gate_and_interpolation(self):
        a,_=load()
        t=np.zeros((2,N))
        t[:,0]=.008,-.004
        t[:,4]=.10,.20
        c=Recovery((a,t))
        terrain=SimpleNamespace(travel=.8,support=lambda _:np.zeros(5))
        trigger=np.array([.14,.15])
        gain=np.ones(2)
        def plan(h):
            return c.plan(terrain,[(.44,h)],.44,trigger,gain)
        for h in (.01,.05,.06,.14):
            self.assertIs(plan(h)[0],trigger)
        self.assertFalse(c.events)
        for h,lead,boost in [(.07,.008,.10),(.075,.002,.15),(.08,-.004,.20)]:
            t1,g1=plan(h)
            self.assertAlmostEqual(t1[0],.14+lead)
            self.assertAlmostEqual(g1[0],1.+boost)
        self.assertEqual(len(c.events),3)
        terrain.travel=3.
        c.drive(terrain,[.68,.68,0.,0.,0.],.68,np.zeros(6))
        self.assertFalse(c.events)

    def test_feedback_fades_at_the_edge(self):
        policy=Recovery()
        self.assertEqual(policy.trim(.1,0.,0.,[]),.1)
        self.assertEqual(policy.trim(.1,.12,0.,[(.30,.08)]),.1)
        self.assertLess(policy.trim(.1,.12,0.,[]),0.)
        self.assertAlmostEqual(policy.trim(.1,.06,.2,[]),-policy.trim(-.1,-.06,-.2,[]))

    def test_layout_equivalence_and_hold(self):
        for name,seed,mm in [('fusion_70',28831,70),('fusion_80',28704,80)]:
            world=course(seed,rise=mm/1000)
            self.assertEqual(world.profile,world_for(name).profile)
            self.assertEqual(world.boxes,world_for(name).boxes)
            validate(dict(course=name,speed=2.2,session='c'*16))
            s=Session(name)
            self.assertIsNotNone(s.recovery)
            s.command(dict(speed=2.2),0.)
            s.step(0.)
            self.assertEqual(s.target,2.2)
            s.command(dict(speed=2.2,turn=.2),.02)
            s.step(.02)
            self.assertEqual(s.target,.8)
            s.step(1.)
            self.assertEqual(s.request,(0.,0.,0.))
        self.assertIsNone(Session('fusion',baseline=True).recovery)
        self.assertIsNone(Session('stairs_80').recovery)

    def test_fork_retains_history_and_independent_state(self):
        a,t=load()
        s=approach(28704,.08,a,False)
        child=fork(s)
        for r in (s,child):
            r.recovery=Recovery((a,t))
            r.driver.lift.recovery=r.recovery
        original=s.p.d.qpos.copy()
        for _ in range(140):
            step(child)
        np.testing.assert_array_equal(s.p.d.qpos,original)
        self.assertFalse(s.recovery.events)
        for _ in range(140):
            step(s)
        np.testing.assert_array_equal(s.p.d.qpos,child.p.d.qpos)
        np.testing.assert_array_equal(s.p.d.qvel,child.p.d.qvel)
        self.assertEqual(s.p.tick,child.p.tick)
        self.assertGreater(len(s.driver.lift.decisions),0)
