"""Invariant checks for the predictive axle-support residual."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session
from .support_policy import Support, INIT, LOW, HIGH, load, save
from .tempo_policy import Tempo


def step(actor, pitch=0., turn_rate=0., forces=(120.,120.,120.,120.)):
    c,s=np.cos(pitch),np.sin(pitch)
    rot=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    actor.force=list(forces)
    return actor.step(None,rot,np.array([0.,0.,turn_rate]),.6,.6,np.zeros(6),np.zeros(2))


class SupportTests(unittest.TestCase):
    def test_weights(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/'support.json'
            for w in (LOW,HIGH,INIT):
                save(p,w)
                load.cache_clear()
                np.testing.assert_array_equal(load(p),w)
            for bad in (LOW-.1,HIGH+.1,INIT[1:],np.full_like(INIT,np.nan)):
                with self.assertRaises(ValueError):
                    save(p,bad)
            p.write_text(p.read_text().replace('support-v1','unknown'))
            load.cache_clear()
            with self.assertRaises(ValueError):
                load(p)

    def test_individual_disturbances(self):
        # Turning alone and a nose-down transient without front overload
        # must not introduce an unexpected rear-leg kick.
        for args in ((0.,2.,(250.,250.,0.,0.)),(.20,1.,(100.,100.,110.,110.))):
            a,b=Support(INIT),Tempo()
            for _ in range(5):
                for x,y in zip(step(a,*args),step(b,*args),strict=True):
                    np.testing.assert_array_equal(x,y)
            self.assertEqual(a.phase,0.)

    def test_feedback_reset_and_decay(self):
        a,b=Support(INIT),Support(INIT,feedback=False)
        for _ in range(5):
            for actor in (a,b):
                legs,delta,turn=step(actor,.13,1.4,(235.,235.,0.,0.))
                self.assertLessEqual(abs(turn),5.)
                self.assertLessEqual(max(abs(delta)),5.)
                self.assertLessEqual(max(abs(legs[:,2])),.4)
        self.assertEqual(b.phase,0.)
        self.assertGreater(a.phase,.8)
        self.assertGreater(max(map(abs,a.support_cmd)),0.)
        phase=a.phase
        for _ in range(120):
            step(a)
            self.assertLessEqual(a.phase,phase)
            phase=a.phase
        self.assertEqual(phase,0.)
        a.reset()
        self.assertEqual(a.support_cmd,[0.]*4)
        self.assertEqual(a.peak,0.)
        self.assertIsNone(a.heading)

    def test_legacy_selection(self):
        self.assertIs(type(Session('quad_52101',use_range=False).quad),Support)
        self.assertIs(type(Session('quad_52101',support=False).quad),Tempo)
        self.assertIs(type(Session('quad_52124',tempo_weights=Tempo().tuning).quad),Tempo)
