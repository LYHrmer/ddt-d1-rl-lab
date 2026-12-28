"""Invariants for online recovery, with no simulation needed for the switching tests."""
import json
import unittest
import numpy as np
from .grip_feedback import CAP,Feedback,decide,room,model,ROOT
from .grip_phase import Phase


class FeedbackControlTests(unittest.TestCase):
    def test_signed_capacity(self):
        u=np.array([0,0,5,0,0,-5])
        self.assertEqual(room(u,(1,1),(0,0)),(0,1))
        self.assertEqual(room(u,(1,1),(0,0),-1),(1,0))
        self.assertEqual(room(u,(0,0),(0,0)),(0,0))
        self.assertLess(room(u,(1,1),(0,1))[1],1.)

    def test_reconsider_both_directions(self):
        # Synthetic weights check decision semantics independently of training.
        w=np.zeros(23)
        w[[0,1,7,11,22]]=[-.5,1,.2,1,.5]
        a=Feedback(weights=w)
        a.contact_phase=(1.,1.)
        a.coord_gain=1.
        base=np.zeros(6)
        states=[]
        for risk in (.08,.7,.4,.05,.91,.02):
            a.risk_pair=(risk,0.)
            a.instability=risk
            cmd=a.respond(base,(),0.,0.,0.)
            states.append(a.in_recovery)
            if not a.in_recovery:np.testing.assert_array_equal(cmd,base)
            else:self.assertGreater(cmd[2],0.)
        self.assertEqual(states,[False,True,True,False,True,False])
        self.assertEqual((a.checks,a.entries,a.exits,a.reentries),(6,2,2,1))
        a.reset()
        self.assertFalse(a.in_recovery)
        self.assertEqual((a.checks,a.entries,a.exits,a.reentries),(0,0,0,0))

    def test_allocation_and_contact_release(self):
        w=np.zeros(23)
        w[[0,1,11,12,22]]=[-.5,1,1,.75,.60]
        a=Feedback(weights=w)
        a.coord_gain=1.
        a.risk_pair=(.99,0.)
        a.instability=.99
        u=np.array([0.,0.,4.5,0.,0.,0.])
        a.contact_phase=(1.,1.)
        d=a.respond(u,(),0.,0.,0.)-u
        self.assertGreater(d[5],d[2])
        a.contact_phase=(1.,0.)
        np.testing.assert_array_equal(a.respond(u,(),0.,0.,0.)[3:],u[3:])
        a.contact_phase=(0.,0.)
        np.testing.assert_array_equal(a.respond(u,(),0.,0.,0.),u)
        self.assertTrue((abs(a.applied_phase)<=CAP).all())

    def test_policy_can_release_when_settled(self):
        w=model()
        self.assertGreaterEqual(w[7]+w[8],-1e-10)
        for active in (True,False):
            self.assertLess(decide(w,(0,0),0,active,0,0,.8),0.)

    def test_native_selection(self):
        from .drive_server import Session
        s=Session('stairs_80',stair_policy='feedback')
        self.assertIsInstance(s.grip,Feedback)
        state=s.snapshot()['recoveryControl']
        self.assertFalse(state['valid'])
        self.assertEqual(state['entries'],0)
        json.dumps(state,allow_nan=False)
        self.assertIs(type(Session('stairs_80',stair_policy='phase').grip),Phase)

    def test_interactive_handoff(self):
        from .drive_server import Session
        s=Session('stairs_80',stair_policy='feedback')
        for i in range(370):
            t=i*.02
            s.command(dict(speed=max(.48,min(.75,.75-(t-2.1)*.23))),t)
            s.step(t)
            if s.grip.in_recovery:break
        self.assertTrue(s.snapshot()['recoveryControl']['active'])
        s.command(dict(speed=-.10),t+.02)
        s.step(t+.02)
        self.assertFalse(s.snapshot()['recoveryControl']['valid'])
        self.assertFalse(s.grip.in_recovery)
        np.testing.assert_array_equal(s.grip.phase_filter,0.)

    def test_paired_traces(self):
        source=json.loads((ROOT/'focus.json').read_text())
        from hashlib import sha256
        self.assertEqual(source['sha256'],sha256((ROOT/'policy.json').read_bytes()).hexdigest())
        for r in source['rows']:
            self.assertEqual(sum(v['valid'] for v in r['after']),r['checks'])
            self.assertEqual(sum(v['changed'] for v in r['after']),r['changes'])
            for v in r['after']:
                self.assertEqual(v['active'],v['valid'] and v['score']>0.)
                self.assertLessEqual(v['changed'],v['active'])
                self.assertTrue(0.<=v['capacity']<=1.)
