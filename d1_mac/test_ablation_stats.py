"""Pairing checks, conditional bootstrap and interrupted-run handling."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from . import ablation_stats as stats


def fixtures():
    for case, v in enumerate([.76,.77,.55,.59]):
        for seed in (100,101):
            for arm in stats.ARMS:
                yield dict(case=case, split='fast' if v>=.75 else 'standard',
                           seed=42, start=.01*case, speed=v, train_seed=seed, arm=arm,
                           complete=1, park_pass=1, active_pass=1, steps_active=4,
                           all_free=0, traverse_mps=v, traverse_s=1.4/v,
                           traverse_rmse_mps=.12, front_impulse_ns=20, rear_impulse_ns=80,
                           total_impulse_ns=100, rear2_impulse_ns=20, rear3_impulse_ns=30,
                           rear2_pre_mm=35, rear3_pre_mm=45, rear2_margin_mm=-5,
                           rear3_margin_mm=-2, max_pitch_deg=12.)


class AblationStatsTests(unittest.TestCase):
    def test_keep_all_starts_and_censor_partial_impulses(self):
        rows = list(fixtures())
        for r in rows:
            if r['arm'] != 'no_residual':
                continue
            if r['case'] == 0:
                r.update(complete=0, park_pass=0, active_pass=0, steps_active=1,
                         traverse_mps=None, traverse_rmse_mps=None, total_impulse_ns=0)
            elif r['case'] == 1:
                r.update(steps_active=3, active_pass=0, total_impulse_ns=175)
        s = stats.summarize(rows,draws=200)
        fast = s['fast']
        self.assertEqual(fast['pairs_per_arm'],4)
        self.assertEqual(fast['common_complete'],2)
        self.assertEqual(fast['arms']['no_residual']['total_impulse_ns']['mean'],175)
        delta = fast['contrasts']['no_residual']
        self.assertEqual(delta['steps_active']['effect'],2)
        self.assertEqual(delta['active_pass']['effect'],1)
        self.assertEqual(delta['traverse_within_10pct']['effect'],.5)
        self.assertEqual(delta['total_impulse_ns']['effect'],75.)
        self.assertEqual(delta['total_impulse_ns']['n'],2)
        self.assertEqual(delta['total_impulse_ns']['missing'],2)
        self.assertEqual(delta['total_impulse_ns']['valid_cases'],1)
        self.assertLess(delta['total_impulse_ns']['valid_draws'],200)
        self.assertEqual(delta['total_impulse_ns']['ci_low'],75.)
        self.assertEqual(s['standard']['contrasts']['no_residual']['total_impulse_ns']['ties'],4)

    def test_bootstrap_resamples_physical_cases_and_preserves_strata(self):
        rows = list(fixtures())
        # Opposite seed effects within case cancel in EVERY paired draw.
        # Opposite speed-group effects cancel only with fixed group sizes.
        for r in rows:
            if r['arm']=='no_hard':
                sign = 1 if (r['train_seed']+r['case'])%2 == 0 else -1
                r['total_impulse_ns'] += 30*sign + (4 if r['split']=='fast' else -4)
        summary = stats.summarize(rows,draws=250)
        self.assertEqual(summary,stats.summarize(reversed(rows),draws=250))
        def effect(block):
            return block['contrasts']['no_hard']['total_impulse_ns']
        pooled = effect(summary['all'])
        self.assertEqual((pooled['effect'],pooled['ci_low'],pooled['ci_high']),(0.,0.,0.))
        self.assertEqual(effect(summary['fast'])['ci_low'],4.)
        self.assertEqual(effect(summary['standard'])['ci_high'],-4.)
        single = effect(summary['fast']['by_seed']['100'])
        self.assertEqual((single['ci_low'],single['ci_high']),(-26.,34.))

    def test_undefined_contrast_and_paired_means(self):
        rows = list(fixtures())
        for r in rows:
            if r['arm']=='no_dev':
                r['traverse_rmse_mps'] = ''
            if r['arm']=='old_reward':
                r['traverse_mps'] *= 1.15
                r['traverse_rmse_mps'] += .08
        s = stats.summarize(rows,draws=40)['all']
        missing = s['contrasts']['no_dev']['traverse_rmse_mps']
        self.assertIsNone(missing['effect'])
        self.assertIsNone(missing['ci_high'])
        self.assertEqual(missing['n'],0)
        self.assertEqual(missing['missing'],8)
        delta = s['contrasts']['old_reward']
        self.assertEqual(delta['active_traverse_within_10pct']['effect'],1)
        self.assertAlmostEqual(delta['traverse_rmse_mps']['effect'],.08)
        self.assertEqual(delta['traverse_rmse_mps']['full_wins'],8)
        json.dumps(s,allow_nan=False)

    def test_refuse_unbalanced_or_unmatched_rows(self):
        rows = list(fixtures())
        clones = [dict(row,case=10) for row in rows if row['case']==0]
        for invalid in (rows[:-1],rows+clones,rows+[rows[0]],rows[:-1]+[dict(rows[-1],start=.04)],
                        rows[:-1]+[dict(rows[-1],arm='unknown')]):
            with self.assertRaises(ValueError):
                stats.paired_grid(invalid)

    def test_csv_to_report(self):
        rows = list(fixtures())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (out/'episodes.csv').open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            stats.write_summary(out)
            summary = json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['all']['arms']['full']['active_pass'],8)
            with (out/'contrasts.csv').open(newline='') as f:
                contrasts = list(csv.DictReader(f))
            self.assertEqual(len(contrasts),3*3*(len(stats.ARMS)-1)*len(stats.CONTRASTS))
            self.assertTrue(all(float(r['effect'])==0 for r in contrasts))


if __name__ == '__main__':
    unittest.main()
