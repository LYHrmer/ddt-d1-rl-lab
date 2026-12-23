"""Audit the published D1 ablation without training again."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import unittest


import numpy as np

from .ablation_eval import ALL, ARMS, SEEDS, cases, digest, seen
from .ablation_stats import summarize

ROOT = Path(__file__).parent/'results/ablation'


def table(path):
    with (ROOT/path).open(newline='') as f:
        return list(csv.DictReader(f))


def report(name):
    return json.loads((ROOT/name).read_text())


class PublishedAblation(unittest.TestCase):
    def test_selection_uses_separate_starts_and_identical_pool(self):
        rolls = defaultdict(set)
        for r in table('development.csv'):
            k = int(r['train_seed']), r['arm'], r['candidate']
            rolls[k].add((int(r['seed']),float(r['speed']),float(r['start'])))
        selected = report('selection.json')['selections']
        self.assertEqual(len(selected),len(SEEDS)*len(ALL))
        hashes = {}
        dev = set(cases('dev'))
        for row in selected:
            s, arm = row['train_seed'],row['arm']
            pool = row['stats']
            hashes[s,arm] = {k:v['sha256'] for k,v in pool.items()}
            self.assertEqual(len(pool),5)
            self.assertEqual(row['sha256'],hashes[s,arm][row['selected']])
            self.assertEqual(row['sha256'],digest(ROOT/'weights'/f'{s}-{arm}.npz'))
            for candidate in pool:
                starts = rolls[s,arm,candidate]
                self.assertEqual(starts,set(seen(s)) if arm=='no_dev' else dev)
                self.assertEqual(len(starts),24)
        for s in SEEDS:
            self.assertEqual(hashes[s,'full'],hashes[s,'no_dev'])

    def test_equal_budgets_and_no_test_leakage(self):
        test = set(cases('test'))
        groups = defaultdict(list)
        for r in table('train/samples.csv'):
            groups[int(r['train_seed']),r['arm']].append(r)
            self.assertNotIn((int(r['seed']),float(r['speed']),float(r['start'])),test)
        for s in SEEDS:
            for arm in ARMS:
                rows = groups[s,arm]
                self.assertEqual(len(rows),384)
                for left,right in zip(rows[::2],rows[1::2]):
                    self.assertEqual((left['sign'],right['sign']),('1','-1'))
                    for key in ('speed','start','seed','tick','dv','source'):
                        self.assertEqual(left[key],right[key])
                if arm=='no_hard':
                    self.assertTrue(all(r['source']=='0' for r in rows))
                self.assertEqual(sum(int(r['precision']) for r in rows),128)

    def test_selected_matrices_reproducible_from_mirrored_returns(self):
        # Reconstruct the optimizer from archived rewards, independent of MuJoCo.
        groups = defaultdict(list)
        for r in table('train/samples.csv'):
            groups[int(r['train_seed']),r['arm']].append(float(r['reward']))
        models = {}
        for (seed,arm),returns in groups.items():
            policy,m,v = np.zeros((3,6,12))
            for step,pairs in enumerate(np.reshape(returns,(24,8,2))):
                fine = step>=16
                if step==16:
                    m.fill(0.)
                    v.fill(0.)
                t = step+1-16*int(fine)
                fraction = 1.-(t-1)/(7 if fine else 15)
                lr = .0016+.009*fraction if fine else .003+.020*fraction
                eps = np.random.default_rng([seed,4,step]).standard_normal((8,6,12))
                advantage = np.tanh((pairs[:,0]-pairs[:,1])/1.5)
                grad = (advantage[:,None,None]*eps).mean(axis=0)
                m = .85*m+.15*grad
                v = .98*v+.02*grad*grad
                policy += lr*(m/(1-.85**t))/(np.sqrt(v/(1-.98**t))+1e-8)
                models[seed,f'{arm}-{step+1}.npz'] = policy.copy()
            models[seed,arm+'-mean.npz'] = (models[seed,arm+'-8.npz']+policy)*.5
        for r in report('selection.json')['selections']:
            seed,arm = r['train_seed'],r['arm']
            with np.load(ROOT/'weights'/f'{seed}-{arm}.npz') as f:
                np.testing.assert_allclose(f['pace'],models[seed,r['selected']],rtol=0.,atol=1.e-12)
                self.assertEqual(f['head'].item(),
                                 {'no_residual':'direct','no_feedback':'hold'}.get(arm,'feedback'))

    def test_recreate_summary_and_all_measured_impulses(self):
        rows = table('episodes.csv')
        published = report('summary.json')
        self.assertEqual(len(rows),120*len(SEEDS)*len(ALL))
        self.assertEqual(published['episodes_sha256'],digest(ROOT/'episodes.csv'))
        self.assertEqual(report('audit.json')['selection_sha256'],digest(ROOT/'selection.json'))
        self.assertEqual(len(table('references.csv')),240)
        result = summarize(rows)
        for split in ('all','fast','standard'):
            self.assertEqual(result[split]['arms'],published[split]['arms'])
            for arm in ALL[1:]:
                metrics = result[split]['contrasts'][arm]
                for k,stats in metrics.items():
                    stored = published[split]['contrasts'][arm][k]
                    for field in ('effect','ci_low','ci_high'):
                        if stats[field] is None:
                            self.assertIsNone(stored[field])
                        else:
                            self.assertAlmostEqual(stats[field],stored[field])
        def key(row):
            return row['case'],row['train_seed'],row['arm']
        levels = defaultdict(list)
        for r in table('risers.csv'):
            levels[key(r)].append(r)
        self.assertEqual(len(levels),len(rows))
        for r in rows:
            steps = levels[key(r)]
            self.assertEqual([s['step'] for s in steps],list('1234'))
            self.assertEqual(int(r['steps_active']),sum(int(s['active']) for s in steps))
            if int(r['complete']):
                total = sum(float(s[a+'_impulse_ns']) for s in steps for a in ('front','rear'))
                self.assertAlmostEqual(total,float(r['total_impulse_ns']))
                self.assertAlmostEqual(1.4,float(r['traverse_s'])*float(r['traverse_mps']))

    def test_replay_is_an_actual_paired_trial(self):
        manifest = report('replay.json')
        scene = report('demo.json')
        demos = scene['scenes']['typical']
        self.assertEqual(set(demos),set(ALL))
        matches = [r for r in table('episodes.csv') if int(r['case'])==manifest['case']
                   and int(r['train_seed'])==manifest['train_seed']]
        self.assertEqual(len(matches),len(ALL))
        for r in matches:
            d = demos[r['arm']]
            self.assertEqual(int(r['seed']),d['seed'])
            self.assertEqual(scene['ablation']['sha256'][r['arm']],
                             digest(ROOT/'weights'/f"{r['train_seed']}-{r['arm']}.npz"))
            for k in ('start','speed','active_pass','steps_passed','traverse_mps','traverse_rmse_mps'):
                if r[k]:
                    self.assertAlmostEqual(float(r[k]),d['result'][k])
                else:
                    self.assertIsNone(d['result'][k])
            for s in d['risers']:
                for ax in ('front','rear'):
                    k = f"{ax}{s['step']}_impulse_ns"
                    if r[k]:
                        self.assertAlmostEqual(float(r[k]),s[ax+'_impulse_ns'])


if __name__=='__main__':
    unittest.main()
