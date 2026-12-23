"""Physical and controller invariants for map-conditioned curriculum learning."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from . import curriculum_policy as policy, curriculum_train as train
from . import curriculum_refine as refine, curriculum_rollout as runner
from . import curriculum_balance as balance, curriculum_atec as atec
from . import curriculum_audit as audit
from .efficient_rollout import begin
from .timing import TimingDriver


class PolicyTests(unittest.TestCase):
    def test_step_datum_missing_support_and_age(self):
        surface = policy.CorridorMap()
        self.assertFalse(surface.support(.6).any())
        surface.last_tick = 9
        surface.stamp.fill(7)
        surface.count.fill(2)
        surface.z[:] = np.where(policy.X[:,None]<.6,-.6,-.52)
        surface.summarize_grid()
        baseline = surface.support(.6)
        np.testing.assert_allclose(baseline,[0.,.08,0.,1.,0.],atol=1.e-9)
        surface.z += 2.
        surface.travel = surface.station*policy.DX
        surface.summarize_grid()
        np.testing.assert_allclose(baseline,surface.support(.6),atol=1.e-9)
        surface.count[policy.X>.60] = 0
        surface.summarize_grid()
        self.assertEqual(surface.support(.60)[1],0.)
        self.assertEqual(surface.support(.60)[3],0.)
        surface.last_tick += 30
        self.assertFalse(surface.support(.60).any())

    def test_map_really_changes_output_at_fixed_face(self):
        def predict(height):
            surface = policy.CorridorMap()
            surface.z[:] = np.where(policy.X[:,None]<.6,.0,height)
            surface.count.fill(3)
            surface.stamp.fill(1)
            surface.last_tick = 5
            surface.summarize_grid()
            head = policy.GridControl(train.initial())
            edges = [(.6,.075)]
            head.project(edges,.62)
            return head.plan(surface,edges,.6,np.zeros(6),np.array([.16,.16]),np.ones(2))
        a = predict(.05)
        b = predict(.075)
        self.assertGreater(np.linalg.norm(a[0]-b[0]),.01)
        self.assertGreater(np.linalg.norm(a[1]-b[1]),.02)

    def test_signed_slope_and_mask(self):
        surface = policy.CorridorMap()
        surface.last_tick = 10
        surface.z[:] = -.34*policy.X[:,None]
        surface.count.fill(2)
        surface.stamp.fill(9)
        surface.summarize_grid()
        self.assertAlmostEqual(surface.road[0],-.34)
        surface.count.fill(0)
        surface.summarize_grid()
        np.testing.assert_array_equal(surface.road,np.zeros(3))

    def test_advance_retreat_and_rehearsal(self):
        self.assertEqual([train.advance(l,r) for l,r in [(0,0),(1,.05),(2,.8),(4,1.)]],[0,0,3,4])
        for stage in range(5):
            examples = list(train.stair_batch(np.random.default_rng(127),0,stage))
            self.assertEqual(len(examples),16)
            self.assertIn((.05,)*4,[m['heights'] for m in examples])
            self.assertTrue(any(max(m['heights'])>.08 for m in examples))
            self.assertTrue(any(m['kind']=='mixed' for m in examples))
        samples = list(atec.cases())
        self.assertEqual([m['kind'] for m in samples if m['group']=='task_a'],list(atec.SEQUENCE))
        self.assertEqual(len(samples),61)
        self.assertTrue(all(m['level']>1 for m in samples if m['group']=='challenge'))
        self.assertTrue({m['layout'] for m in audit.fresh()}.isdisjoint(
                         m['layout'] for m in audit.fresh(audit.CONFIRM)))

    def test_switching_feedback_does_not_reuse_inactive_arm(self):
        m = train.draw(np.random.default_rng(17),'hf_pyramid_slope',.72,tile=6,level=.45)
        a = train.initial()
        b = a.copy()
        b[policy.P:] = .5
        rows,ticks = runner.evaluate((m,[a,b]))
        self.assertEqual(ticks,0)
        self.assertNotEqual(rows[0]['reward'],rows[1]['reward'])
        self.assertEqual(rows[1],runner.evaluate((m,[b]))[0][0])

    def test_parent_fork_and_saved_controller_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'a.npz'
            dst = Path(tmp)/'b.npz'
            weights = train.initial()
            weights[policy.P:] = .11
            policy.save(src,weights)
            z = refine.warm()
            z[5] = .3
            alt = z*.4
            balance.save(dst,src,alt)
            rng = np.random.default_rng(211)
            for spec in (train.draw(rng,'test',.58,.08,noise=1.),
                         train.draw(rng,'hf_pyramid_slope_inv',.62,level=.7,noise=0.)):
                paired = refine.trial((src,spec,[z,alt]))[1]
                world,audit_type,drive = runner.scene(spec)
                run = begin(spec,audit_type,template=lambda i:TimingDriver(i,dst,d435=True),
                            world=world,drive_m=drive)
                self.assertIs(run.driver.driver.map,run.driver.driver.lift.prior.terrain)
                self.assertEqual(paired,refine.measure(run,spec,drive))
                self.assertTrue(run.driver.driver.lift.handover.changed)


if __name__=='__main__':
    unittest.main()
