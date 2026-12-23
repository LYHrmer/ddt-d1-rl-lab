"""Closed-loop regressions for the published PPO timing actor."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from .mixed import START, DT, Driver, episode, course
from .timing import TimingDriver
from .timing_eval import Recorder
from task_a.tools.d1g2_taska_sequence import SequenceLift
from task_a.tools.d1g2_taska_timing import TimedLift

WEIGHTS = Path(__file__).parent/'results/timing/timing.npz'


class TimingTests(unittest.TestCase):
    def test_original_second_riser_stall(self):
        w = course('stairs',seed=203,offset=-.17)
        stop = START+round(5./.6/DT)
        def play(driver):
            ctrl = Recorder(driver,'test')
            row,detail,_ = episode(w,ctrl,.6,stop,.083)
            ctrl.annotate(row,detail)
            return row,detail[1]
        old,edge = play(Driver(43))
        self.assertEqual(old['steps_passed'],1)
        self.assertIsNone(edge['rear_loaded_ms'])
        with patch.object(SequenceLift,'step',side_effect=AssertionError('Legacy timing called')):
            now,new_edge = play(TimingDriver(43,WEIGHTS))
        self.assertEqual(now['steps_passed'],4)
        self.assertTrue(now['active_pass'])
        self.assertIsNotNone(new_edge['rear_loaded_ms'])
        self.assertGreater(new_edge['rear_pre_mm'],edge['rear_pre_mm'])

    def test_blind_and_stop(self):
        driver = TimingDriver(43,WEIGHTS)
        driver.mode = 'blind'
        result,_,_ = episode(course('stairs'),driver,.6,START+round(5./.6/DT))
        self.assertEqual(result['bursts'],0)
        self.assertIsNone(result['first_fix_ms'])
        self.assertEqual(driver.lift.plans,[])

    def test_hold_one_decision_per_track(self):
        calls = []
        def policy(obs):
            calls.append(obs)
            return np.array([-.15,.8])
        scheduler = TimedLift(lambda obs:np.ones(6),policy)
        body = np.array([.6,.6,0.,0.,0.,0.,0.,0.])
        for i in range(55):
            scheduler.step(body,.4,[(.70-.012*i,.05),(1.-.012*i,.05)])
        self.assertEqual(len(calls),2)
        self.assertFalse(np.array_equal(calls[0],calls[1]))
        body[0] = 0.
        self.assertFalse(np.any(scheduler.step(body,.4,[(.1,.05)])))
        self.assertEqual(scheduler.plans,[])


if __name__=='__main__':
    unittest.main()
