"""Verify paired continuous-action replays, sensor measurements and forecast clocks."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .chain_replay import verify_motor, windows
from .delta_replay import continuous, counter, intervention


class DeltaReplayTests(unittest.TestCase):
    def test_intervention_chosen_without_outcome(self):
        neutral=dict(deltaAction=[0.,0.,-1.],chainAction=0)
        proposed=dict(neutral,chainAction=5)
        changed=dict(neutral,deltaAction=(.15,.03,.47))
        self.assertEqual(intervention([proposed,changed,changed]),(1,0))
        self.assertEqual(intervention([neutral,proposed,neutral]),(1,5))
        self.assertIsNone(intervention([neutral]))

    def test_continuous_action_and_std(self):
        g=SimpleNamespace(in_recovery=True,settle_age=2,delta_action=(.76,-.53,.41),
                          traction_std=.63)
        self.assertEqual(continuous(g),dict(deltaAction=g.delta_action,tractionStd=.63))
        for key,v in [('traction_std',-.01),('traction_std',float('nan')),
                      ('delta_action',(.3,.5,.99)),('delta_action',(.3,.5,-.20)),
                      ('delta_action',(float('inf'),.4,.5))]:
            with patch.object(g,key,v),self.assertRaises(ValueError):
                continuous(g)
        g.delta_action=(0.,0.,-1.)
        self.assertEqual(continuous(g)['deltaAction'],(0.,0.,-1.))
        g.settle_age=1
        self.assertEqual(continuous(g),{})

    def test_cumulative_propel_and_actual_wheel_rates(self):
        profile=[(0,0),(1,0),(1,.08),(2,.08),(2,.16),(3,.16),(3,.24),(4,.24),(4,.32)]
        d=SimpleNamespace(qvel=np.zeros(22),qfrc_actuator=np.zeros(22),qpos=np.zeros(23))
        d.qvel[9:22:4]=[2.,6.,-3.,1.]
        p=SimpleNamespace(m=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),d=d,
                          transferred=0.,pending_share=None,applied_share=None)
        sim=SimpleNamespace(world=SimpleNamespace(profile=profile),p=p,
                            sensors=SimpleNamespace(record=lambda p,a: None),
                            grip=SimpleNamespace(in_recovery=False))
        flush=counter(sim)
        # Three out of ten samples are outside the integration region.
        samples=[(10.,-8.)]*5+[(-20.,4.)]*5
        with patch('d1_mac.chain_replay.traction',side_effect=[(0.,0.),*samples]):
            initial=flush(True)
            self.assertEqual((initial['frontRate'],initial['rearRate']),(4.,-1.))
            for i in range(10):
                d.qpos[0]=i*.6
                sim.sensors.record(p,None)
            values=flush(False)
            self.assertAlmostEqual(values['frontNs'],.08)
            self.assertAlmostEqual(values['rearNs'],.024)
            self.assertAlmostEqual(values['frontUsefulNs'],.02)

    def test_independent_decision_clocks(self):
        records=[]
        for start in (1,4):
            frames=[dict(t=i*.02,frontUsefulNs=i) for i in range(11)]
            for i in range(start,len(frames)):
                frames[i].update(mode=0,chainAction=3,chosen=i==start,chainValue=.12,
                                 prediction=3.,ratePair=(i*.01,0.),driveShare=-1.,
                                 tractionStd=.73,deltaAction=(.12,-.15,-1.),decisionNumber=1)
            r=[dict(decisionTime=(start-1)*.02)]
            windows(frames,r,extra=('deltaAction','tractionStd'))
            records.append(r[0])
        self.assertEqual([r['ticks'] for r in records],[10,7])
        self.assertEqual([r['realized'] for r in records],[55,49])
        self.assertNotIn('previousRealized',records[1])
        frames[7]['tractionStd']=.1
        with self.assertRaises(ValueError):
            windows(frames,r,extra=('deltaAction','tractionStd'))

    def test_prior_forecast_rechecked_against_prior_log(self):
        r=dict(pose=0,mode=1,chainAction=7,chainValue=.18,prediction=2.,
               blend=[.2,.2,.6],tractionValues=[.1,.4],decisionTime=.2,realized=1.8,ticks=10)
        d=dict(previousDecisions=[r],tracks=[dict(frames=[dict(delayedShare=.5,transferred=.1)]),{}])
        row=dict(prior_choices=[[0,1,7,.18,2.,.2,.2,.6,.1,.4]],prior_requested=1,
                 prior_forecasts=[[10,.2,1.8,True]],prior_moved=1,prior_transfer=.1)
        verify_motor(row,d,previous=True)
        for k,v in [('prior_moved',0),('prior_transfer',.2),('prior_choices',[]),
                    ('prior_forecasts',[[9,.2,1.8,True]])]:
            with self.assertRaises(ValueError):
                verify_motor(dict(row,**{k:v}),d,previous=True)
