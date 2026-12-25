"""Synthetic tests only. No D1 electrical measurement or upstream checkout required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import motor_fit as fit


class TestMotorFit(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)/'axes.csv'
        self.k = dict(wheelCopper=.08,wheelSpeed=.002,wheelIdle=.35,
                      legCopper=.015,legSpeed=.007,legIdle=.18)

    def write(self, rows):
        with self.path.open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(fit.FIELDS)
            w.writerows(rows)

    def synthetic(self, bus='group', regen=0.):
        random = np.random.default_rng(42)
        rows = []
        for i in range(40):
            sample, powers = [], {}
            for g,n in [('wheel',4),('leg',12)]:
                v = random.uniform(.2,8.,n)*random.choice([-1.,1.],n)
                tau = random.uniform(.1,4.,n)*np.sign(v)
                if i>=30:
                    # One axis returns power while a very weak brake on
                    # the next consumes more in losses than it absorbs.
                    v[:2],tau[:2] = [8.,1.],[-3.,-.01]
                p = tau*v+self.k[g+'Copper']*tau**2+self.k[g+'Speed']*v**2+self.k[g+'Idle']
                powers[g] = np.where(p>=0,p,regen*p).sum()
                sample += [[i*.002,g,m,v[m],tau[m]] for m in range(n)]
            for row in sample:
                watts = powers[row[1]] if bus=='group' else sum(powers.values())
                rows.append([*row,watts])
        return rows

    def test_known_coefficients_and_clipping(self):
        for regen in (0.,.55,1.):
            with self.subTest(regen=regen):
                self.write(self.synthetic(regen=regen))
                k,stats = fit.fit_d1(self.path,regen=regen)
                self.assertEqual(set(k),set(self.k)|{'regen'})
                self.assertEqual(k['regen'],regen)
                for name,value in self.k.items():
                    self.assertAlmostEqual(k[name],value,places=10)
                self.assertEqual(stats['axisRows'],640)
                self.assertEqual(stats['all']['samples'],80)
                self.assertEqual(stats['brakingExcluded'],0 if regen==1 else 20)
                self.assertLess(stats['all']['rmseW'],1e-10)

    def test_shared_bus_cli(self):
        self.write(self.synthetic(bus='shared'))
        with self.assertRaisesRegex(ValueError,'idle'):
            fit.fit_d1(self.path,bus='shared')
        out = self.path.with_suffix('.json')
        report = self.path.with_suffix('.metrics.json')
        fit.main(['d1',str(self.path),'--bus','shared','--leg-idle','.18',
                  '--out',str(out),'--report',str(report)])
        k = json.loads(out.read_text())
        for name,value in self.k.items():
            self.assertAlmostEqual(k[name],value,places=10)
        metrics = json.loads(report.read_text())
        self.assertEqual(metrics['all']['samples'],40)
        self.assertLess(metrics['braking']['maeW'],1.e-10)

    def test_reject_bad_log(self):
        rows = self.synthetic()
        for bad in ([], rows[:-1], rows+[rows[-1]], rows[16:]+rows[:16]):
            self.write(bad)
            with self.assertRaises(ValueError):
                fit.fit_d1(self.path)
        for column,value in [(0,float('nan')),(1,'pump'),(2,''),(3,'oops'),
                             (4,float('inf')),(5,0.)]:
            with self.subTest(column=column):
                bad = rows[1].copy()
                bad[column] = value
                self.write(rows[:1]+[bad]+rows[2:])
                with self.assertRaises(ValueError):
                    fit.fit_d1(self.path)
        self.write(rows)
        for kw in [dict(regen=1.1),dict(leg_idle=-1.),dict(wheel_idle=float('nan'))]:
            with self.assertRaises(ValueError):
                fit.fit_d1(self.path,**kw)

    def test_excitation_and_nonnegative_solution(self):
        x = np.arange(1.,11.)
        with self.assertRaisesRegex(ValueError,'Unidentifiable'):
            fit.solve(np.column_stack((x,2*x,np.ones_like(x))),x)
        with self.assertRaises(ValueError):
            fit.solve(np.eye(3),np.ones(3))
        design = np.column_stack((x,np.ones_like(x)))
        k,_ = fit.solve(design,12-x)
        # Projecting an unconstrained slope to zero without refitting
        # the constant would give 12, not the constrained minimizer.
        np.testing.assert_allclose(k,[0.,6.5],atol=1.e-12)

    def test_reference_channels_and_sign(self):
        header = ['timestamp_current','current','timestamp_give_current','give_current',
                  'timestamp_motor_chassis[0].given_current','motor_chassis[0].given_current',
                  'timestamp_motor_chassis[0].speed_rpm','motor_chassis[0].speed_rpm']
        with self.path.open('w',newline='') as f:
            csv.writer(f,delimiter=';').writerows([
                header,[10,-.2,10,-8192,11,123,11,955],
                header,[12,.3,12,-8192,13,999,14,-955]])
        x,y,shaft,stats = fit._reference_file(self.path)
        self.assertEqual(stats['repeatedHeaders'],1)
        self.assertEqual(stats['maxSkewMs'],2)
        np.testing.assert_allclose(y,[-.2*24.56,.3*24.56])
        np.testing.assert_allclose(shaft,np.array([-1,1])*300*187/3591)
        np.testing.assert_allclose(x,[[955**2,8192**2,1]]*2)


if __name__ == '__main__':
    unittest.main()
