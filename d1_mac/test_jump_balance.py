"""Motor-level landing regression. Run python -m unittest d1_mac.test_jump_balance."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from .jump_balance import balance_action,balance_weights
from .jump_balance_train import CLEAN,RUN,Sample,flat_work,trial
from .jump_motor import jump_action


class LandingTest(unittest.TestCase):
    def test_idle_and_takeoff_unchanged(self):
        for frame in [None,-1,*range(31),49,50]:
            wheel,legs = jump_action(min(49,max(0,frame or 0)))
            self.assertEqual(balance_action(frame,.08,-.12,(.5,.1,0),wheel,legs),(wheel,legs))

    def test_work_and_nominal_recovery(self):
        sample = Sample(RUN)
        old = sample.run(None,CLEAN,True)
        learned = sample.run(balance_weights(),CLEAN,True)
        self.assertTrue(old['passed'] and learned['passed'] and learned['settled'])
        self.assertLess(learned['pitchDeg'],old['pitchDeg'])
        self.assertLess(learned['settleS'],.2)
        self.assertAlmostEqual(learned['positiveJ'],371.89,delta=3.)
        self.assertAlmostEqual(flat_work(.8)['positiveJPerM'],52.1,delta=2.)

    def test_sensor_feedback(self):
        event = (RUN,32,2,24.,42.)
        case = trial((event,balance_weights()))
        self.assertTrue(all(case[key]['settled'] for key in ('old','frozen','closed')))
        self.assertLess(case['closed']['settleS'],case['old']['settleS'])
        self.assertLess(case['closed']['tiltDeg'],case['frozen']['tiltDeg'])

    @unittest.skipUnless(shutil.which('node'),'Node required to compare JS and Python')
    def test_browser_equivalence(self):
        rows,expected = [],[]
        rng = np.random.default_rng(35279)
        for i in range(200):
            frame = i%50
            wheel,legs = jump_action(frame)
            pitch,roll = rng.uniform(-.12,.12,2)
            gyro = rng.uniform(-3.,3.,3).tolist()
            rows.append([frame,pitch,roll,gyro,dict(base=wheel,legs=np.ravel(legs).tolist())])
            base,offsets = balance_action(frame,pitch,roll,gyro,wheel,legs)
            expected.append([base,*np.ravel(offsets)])
        js = """
        import {balanceAction} from './jump_balance.js';
        import {readFileSync} from 'node:fs';
        const rows=JSON.parse(readFileSync(0,'utf8'));
        console.log(JSON.stringify(rows.map(row=>{
          const {base,legs}=balanceAction(...row);
          return [base,...legs];
        })));
        """
        data = subprocess.run(['node','--input-type=module','-e',js],cwd=Path(__file__).parent,
                              input=json.dumps(rows),text=True,capture_output=True,check=True)
        np.testing.assert_allclose(json.loads(data.stdout),expected,rtol=0,atol=1e-12)


if __name__=='__main__':
    unittest.main()
