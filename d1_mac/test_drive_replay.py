"""Reproduce the #5180 slowdown and verify timestamps for two signed force traces."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from .d435_run import drive_approaches, DriveImpulses
from .mixed_view import validate_split


class DriveReplayTests(unittest.TestCase):
    def test_matched_approach_and_order(self):
        plan = json.loads((Path(__file__).parent/'results/balance/slowdown.json').read_text())
        mid, low = drive_approaches(plan)
        self.assertEqual(mid, ('mid',.5801223105772354,0.,42,-.0906587557290715))
        self.assertEqual(low[0], 'low')
        source = dict(drive=plan,scenes={})
        for name, spec in plan.items():
            clips = {k:[dict(q=[spec['x']], target=v) for v in (0.,spec['speed'],0.)]
                     for k in ('auto','wheels')}
            source['scenes'][name] = dict(clips=clips)
        validate_split(source)
        source['scenes']['mid']['clips']['wheels'][1]['target'] = .60
        with self.assertRaises(ValueError):
            validate_split(source)
        for key,value in (('case',5181),('speed',.580),('seed',41),('x',-.091)):
            with self.assertRaises(ValueError):
                drive_approaches(plan|{'mid':plan['mid']|{key:value}})

    def test_distinguishes_risers_and_contact_frame(self):
        class Fake:
            def __init__(self):
                self.count = 10
                self.stairs = [object() for _ in range(4)]
                self.upward = {s:[0.]*4 for s in self.stairs}
                self.force = np.array([100.,0.,0.,0.,0.,0.])

            def pre_contact(self,p,i,step,j):
                self.upward[step][j] += 1.

            def metrics(self,p,term):
                self.detail = [dict(front_upward_impulse_ns=sum(v[:2]),
                                    rear_upward_impulse_ns=sum(v[2:]))
                               for v in self.upward.values()]
                return {}

        class Observer(DriveImpulses, Fake):
            pass

        # Net world-x impulse must account for the wheel being geom1 or geom2.
        contacts = [NS(geom2=k,frame=np.eye(3).ravel()) for k in (0,1)]
        plant = NS(d=NS(contact=contacts),w=list(range(4)))
        audit = Observer()
        first, second, third, _ = audit.stairs
        for step,j in [(second,2),(third,2),(first,0),(second,3),(third,0)]:
            audit.pre_contact(plant,0,step,j)
        audit.count += 1
        audit.pre_contact(plant,0,third,1)
        audit.pre_contact(plant,0,third,1)
        row = audit.metrics(plant,None)
        self.assertEqual(row['drive_impulses']['rear2'], [(20,2.)])
        self.assertEqual(row['drive_impulses']['front3'], [(20,.2),(22,-.4)])
        self.assertAlmostEqual(row['front3_jx_ns'], -.2)


if __name__ == '__main__':
    unittest.main()
