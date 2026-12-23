"""Regression tests for passive contacts, across-riser isolation and parking."""
import json
import unittest

from .mixed_audit import MixedAudit, _Riser
from .step_env import BRAKE, N, START, ZERO, Plant, scene


class MixedAuditTests(unittest.TestCase):
    def test_flight_on_previous_riser_cannot_count_twice(self):
        s = _Riser(2.3,.10,.05,False)
        for j in range(4):
            for _ in range(20):
                s.update(j,2.1,.075,.24)
            s.armed[j] = True
            # A command still active at landing is not a new flexion.
            for _ in range(20):
                s.update(j,2.1,.075,.24)
            s.update(j,2.1,.05,0.)
            for _ in range(9):
                s.update(j,2.12,.064,.24)
        row = s.detail(1)
        self.assertEqual(row['active'],0)
        self.assertEqual(row['rear_command_air_ms'],18)
        for j in range(4):
            s.update(j,2.13,.064,.24)
        self.assertEqual(s.detail(1)['active'],1)

    def test_contact_ends_lift_window(self):
        s = _Riser(2.,.04,0.,True)
        for j in range(4):
            for _ in range(12):
                s.update(j,1.86,.012,0.)
            if j==3:
                s.touch[j] = 24
            for _ in range(12):
                s.update(j,1.93,.025,.22)
        row = s.detail(0)
        self.assertEqual(row['front_active'],1)
        self.assertEqual(row['rear_active'],0)
        self.assertEqual(row['active'],0)
        self.assertAlmostEqual(row['rear_pre_mm'],12)
        self.assertEqual(row['rear_air_ms'],24)
        self.assertEqual(row['rear_command_air_ms'],0)

    def test_flat_requires_brake_samples(self):
        p = Plant(scene(False))
        audit = MixedAudit(p,[],50)
        for i in range(125):
            term = p.advance(.2 if i<50 else 0.,ZERO,audit)
            if i == 60:
                self.assertEqual(audit.metrics(p,term)['park_pass'],0)
        result = audit.metrics(p,term)
        self.assertEqual(result['park_pass'],1)
        self.assertEqual(result['active_pass'],0)
        self.assertEqual(audit.detail,[])
        json.dumps(result,allow_nan=False)

    def test_real_single_step_compatible_with_published_actor(self):
        from .atec_bridge import PUBLISHED, DepthController, Actor, load_base
        p = Plant(scene())
        p.reset(1.30)
        audit = MixedAudit(p,[(2.5,.04)],BRAKE)
        controller = DepthController(p,load_base(PUBLISHED/'p0-42.npz'))
        actor = Actor(PUBLISHED/'p1-42.npz')
        for i in range(N):
            obs = controller.observe(.70 if START<=i<BRAKE else 0.)
            term = p.advance(controller.wheel,controller.correction(actor(obs)),audit)
            self.assertFalse(term)
        result = audit.metrics(p,term)
        self.assertEqual(result['active_pass'],1)
        self.assertEqual(result['steps_passed'],1)
        self.assertGreaterEqual(result['sustained_ms'],100)
        self.assertGreater(audit.detail[0]['front_pre_mm'],40)
        self.assertGreater(audit.detail[0]['rear_pre_mm'],40)
        json.dumps([result,audit.detail],allow_nan=False)


if __name__=='__main__':
    unittest.main()
