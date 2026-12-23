"""Shared clock, historical identity and speed tolerances for #5180."""
import csv
import tempfile
from pathlib import Path
import unittest

from . import drive_diagnose as d
from .balance_audit import BASELINE as PREVIOUS


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


class DriveDiagnoseTests(unittest.TestCase):
    def test_exact_and_nearby_approaches(self):
        grid = list(d.grid())
        self.assertEqual(len(set(grid)), 25)
        self.assertEqual(grid[0], ('mid', 42, .5801223105772354, -.0906587557290715))
        exact = list(d.exact580())
        self.assertEqual(len(set(exact)), 51)
        self.assertEqual({r[2] for r in exact}, {.580})
        self.assertEqual([(r[1],r[3]) for r in exact], [(r[1],r[3]) for r in d.fixed_speed()])
        self.assertFalse(set(grid) & set(exact))

    def test_preserve_failed_rows_and_bounds(self):
        rows = [dict(index=i, speed=1., mode='before', active=active, park=active,
                     actual=v, hit=int(active and v>=.9), bias=100*(v-1.) if v else None)
                for i,(v,active) in enumerate(((.95,1),(1.05,1),(.94,1),(None,0),(1.,0)))]
        report = d.summarize(rows)
        self.assertEqual(report['before']['within_5pct'], 2)
        self.assertEqual(report['before']['completed_windows'], 4)
        self.assertEqual(report['before']['missed'], [3,4])
        self.assertIsNone(report['after']['mean_abs_bias_pct'])

    def test_replay_against_published_policies(self):
        # Only the original case. Swap the prior arms to test both results.
        rows = [d.measure((path, mode, 0, next(d.grid())))
                for path, mode in ((d.BASELINE,'before'), (PREVIOUS,'after'))]
        self.assertEqual([r['hit'] for r in rows], [0,1])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            d.trace(out, PREVIOUS, rows)
            self.assertTrue((out/'trace5180.png').read_bytes().startswith(b'\x89PNG'))
            actual = table(out/'trace5180.csv')
        saved = table(d.BASELINE.parent/'trace5180.csv')
        self.assertEqual(len(actual), 1052)
        for mode, other in (('before','after'),('after','before')):
            trace = [r for r in actual if r['mode']==mode]
            self.assertEqual(trace, [r | dict(mode=mode) for r in saved if r['mode']==other])
            elapsed = [int(r['time_ms']) for r in trace]
            self.assertEqual(elapsed, list(range(4350, 5401, 2)))
            dx = sum(2.*float(r['vx_mps']) for r in trace if r['in_dx180']=='1')
            self.assertAlmostEqual(dx, next(r['dx2'] for r in rows if r['mode']==mode))
        baseline = [r | dict(mode='before') for r in table(d.BASELINE.parent/'near5180.csv')
                    if r['mode']=='after']
        baseline[0] = rows[0]
        d.check_previous(baseline)
        with self.assertRaises(ValueError):
            d.check_previous([rows[0] | dict(dx2=0.)] + baseline[1:])


if __name__ == '__main__':
    unittest.main()
