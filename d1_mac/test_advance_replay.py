"""The two #3353 clips must share an approach and preserve missing events."""
import csv
from pathlib import Path
import unittest

from d1_gpu_lab.assets import initial_qpos

from .d435_run import advance_approach, advance_metrics, rear_progress
from .mixed_scene import course
from .mixed_view import validate_split


class AdvanceReplayTests(unittest.TestCase):
    def test_historical_failure_and_paired_clock(self):
        old, plan = advance_approach()
        self.assertEqual(old, Path(__file__).parent/'results/smooth/smooth.npz')
        with (old.parent/'regression/failures.csv').open() as src:
            failure, = csv.DictReader(src)
        self.assertEqual(plan, dict(mid=dict(case=int(failure['case']), seed=int(failure['seed']),
                                             x=float(failure['start']), speed=float(failure['speed']))))
        spec = plan['mid']
        clips = {k:[dict(q=[spec['x']], target=v) for v in (0., spec['speed'], 0.)]
                 for k in ('auto','wheels')}
        source = dict(advance=plan, scenes=dict(mid=dict(clips=clips)))
        validate_split(source)
        clips['wheels'][0]['target'] += .01
        with self.assertRaises(ValueError):
            validate_split(source)
        clips['wheels'][0]['target'] = 0.
        spec['seed'] += 1
        with self.assertRaises(ValueError):
            validate_split(source)

    def test_second_lift_did_not_clear_step(self):
        step = dict(step=2, active=1, passed=0, rear_upward_impulse_ns=215.87)
        self.assertEqual(advance_metrics([step]), dict(step2_passed=0, rear2_observed_ns=215.87))

    def test_displacement_uses_application_tick(self):
        model = course('stairs', d435=True).model
        frames = []
        for index in range(13):
            q = initial_qpos(model).copy()
            q[0] = .001*index**2
            frames.append(dict(q=q))
        # Issued at tick 2, applied at tick 3. Tick 12 is 180 ms later.
        progress = rear_progress(model, frames, 40)
        self.assertAlmostEqual(progress['rear2_dx180_mm'], 135.)
        self.assertAlmostEqual(progress['rear2_wheel_dx180_mm'], 135.)
        for issue in (None, 60):
            self.assertEqual(rear_progress(model, frames, issue),
                             dict(rear2_dx180_mm=None, rear2_wheel_dx180_mm=None))
        with self.assertRaises(ValueError):
            rear_progress(model, frames, 3)


if __name__ == '__main__':
    unittest.main()
