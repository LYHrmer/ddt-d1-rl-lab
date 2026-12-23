"""Check that shared approaches save work without changing scores or random inputs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from . import efficient_rollout as rollout, efficient_train as train
from .confidence_audit import get_case
from .confidence_train import TargetAudit, measure as training_score
from .robust_audit import measure as reference
from .robust_env import run_episode


class SharedApproachTests(unittest.TestCase):
    def test_combined_pair_and_repeated_arm_match_independent_episodes(self):
        m = get_case('prior_combined',6350)
        w = rollout.velocity(rollout.BASELINE)
        changed = w+.15
        # A duplicate on the last branch checks that simulating the earlier
        # copies did not mutate the original model, RNG state or controller.
        modes = ('before','after','before')
        results,ticks = rollout.evaluate_group((m,modes,[w,changed,w]))
        self.assertGreater(ticks,0)
        self.assertEqual(results[0],results[2])
        self.assertEqual(results[0][0]['dropped_frames'],17)
        self.assertEqual(results[0][0]['camera_frames'],95)
        self.assertEqual(results[0],reference((rollout.BASELINE,'before',m)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'candidate.npz'
            rollout.save(path,changed)
            np.testing.assert_array_equal(rollout.velocity(path),changed)
            self.assertEqual(results[1],reference((path,'after',m)))
        self.assertNotEqual(results[0][0]['x_end'],results[1][0]['x_end'])

    def test_training_scores_match_with_independent_sensor_seed(self):
        m = get_case('local_random',6506)
        self.assertNotEqual(m['noise_seed'],m['sensor_seed'])
        w = rollout.velocity(rollout.BASELINE)
        variants = [w+.07,w-.07]
        rows,ticks = rollout.train_group((m,variants))
        self.assertGreater(ticks,0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'speed.npz'
            for variant,actual in zip(variants,rows,strict=True):
                rollout.save(path,variant)
                row,steps,_ = run_episode(path,m['seed'],m['speed'],m['start'],
                    scenario=m['scenario'],noise_seed=m['noise_seed'],
                    sensor_seed=m['sensor_seed'],audit_type=TargetAudit)
                self.assertEqual(actual,training_score(row,steps,m['speed']))
        single,saved = rollout.train_group((m,[variants[0]]))
        self.assertEqual(saved,0)
        self.assertEqual(single,[rows[0]])

    def test_reject_change_to_prebranch_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'invalid.npz'
            with np.load(rollout.BASELINE,allow_pickle=False) as data:
                fields = dict(data)
            for name in ('confidence','transfer'):
                changed = fields[name].copy()
                changed[0] += .001
                np.savez(path,**{**fields,name:changed})
                with self.assertRaises(ValueError):
                    rollout.velocity(path)
            np.savez(path,**fields,extra=0.)
            with self.assertRaises(ValueError):
                rollout.velocity(path)
            for bad in (np.zeros(8),np.zeros((3,3)),np.full(9,np.inf),np.full(9,np.nan)):
                with self.assertRaises(ValueError):
                    rollout.save(path,bad)
        with self.assertRaises(ValueError):
            rollout.group({},[],TargetAudit)


class TrainingBatchTests(unittest.TestCase):
    def test_balanced_batches_across_updates(self):
        rng = np.random.default_rng(train.SEED)
        seen = set()
        modes = set()
        for step in range(1,13):
            batch = list(train.cases(rng,step))
            self.assertEqual(len(batch),8)
            self.assertEqual({m['seed'] for m in batch},{41,42,43})
            for m,(lo,hi) in zip(batch,train.BANDS*2,strict=True):
                self.assertTrue(lo<=m['speed']<hi)
                self.assertTrue(-.35<=m['start']<.35)
                self.assertNotIn(m['noise_seed'],seen)
                seen.add(m['noise_seed'])
                modes.add(m['scenario'])
        self.assertEqual(modes,set(train.SCENARIOS))
        dev_rng = np.random.default_rng(train.SEED+1)
        dev = [m for i in range(1,6) for m in train.cases(dev_rng,i,dev=True)]
        self.assertEqual(sum(m['scenario']=='clean' for m in dev),20)
        self.assertTrue(seen.isdisjoint(m['noise_seed'] for m in dev))

    def test_directions_only_change_contributing_speed_anchors(self):
        speeds = (.49,.545,.56,.60,.68,.71,.75,.8)
        expected = ((1,0,0),(1,0,0),(1,1,0),(0,1,0),
                    (0,1,0),(0,1,1),(0,0,1),(0,0,1))
        raw = np.random.default_rng(27).standard_normal((len(speeds),9))
        batch = [dict(speed=speed) for speed in speeds]
        changed = train.directions(np.random.default_rng(27),batch)
        np.testing.assert_array_equal(changed,raw*np.repeat(expected,3,axis=1))

    def test_longer_jobs_first_and_original_order_before_reduction(self):
        batch = [dict(speed=v) for v in (.7,.5,.6)]
        weights = [[i,-i] for i in (1,2,3)]
        pool = Mock()
        def process(fn,tasks):
            self.assertIs(fn,rollout.train_group)
            self.assertEqual(tasks,[(batch[i],weights[i]) for i in (1,2,0)])
            return [([dict(reward=w) for w in pair],10*pair[0]) for _,pair in tasks]
        pool.map.side_effect = process
        rows,saved = train.collect(pool,batch,weights,['plus','minus'])
        self.assertEqual(saved,60)
        for i,pair in enumerate(rows):
            self.assertEqual([r['variant'] for r in pair],['plus','minus'])
            self.assertEqual([r['reward'] for r in pair],weights[i])
            self.assertTrue(all(r['speed']==batch[i]['speed'] for r in pair))


if __name__=='__main__':
    unittest.main()
