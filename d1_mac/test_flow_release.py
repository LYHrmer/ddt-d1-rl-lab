"""Verify the web policy, unchanged baseline, disjoint tests and reported counts."""
import json
from pathlib import Path
import unittest

from . import web_flow, web_flow_progress
from .flow_speed import ARCHIVE, GRIDS
from .relay_audit import summarize
from .support_terrain import summarize as terrain_stats
from .web_flow_approach import ANCHORS

ROOT = Path(__file__).parent/'results/flow'


def read(name):
    return json.loads((ROOT/name).read_bytes())


class FlowRelease(unittest.TestCase):
    def test_policy(self):
        result = read('web-policy.json')
        self.assertEqual(result['version'],'D1-flow-web-v1')
        self.assertEqual(result['parameters'],dict(**read('recovery-policy.json'),
            approach=read('approach-policy.json'),progress=read('progress-policy.json')))
        self.assertEqual(len(result['parameters']['approach']['weights']),10)
        for name in ('front','rear'):
            self.assertEqual(len(result['parameters'][name]),11)
        fit = read('progress-training.json')
        self.assertEqual([list(web_flow_progress.rank(batch)) for batch in fit['rows']],fit['scores'])
        self.assertEqual(fit['chosen'],max(range(len(fit['scores'])),key=fit['scores'].__getitem__))

    def test_training_and_holdouts(self):
        a,b,c = [read(k+'-training.json') for k in ('approach','recovery','progress')]
        self.assertEqual([a['trials'],b['trials'],c['trials']],[188,204,135])
        trials = [row for group in a['batches'].values() for row in group['rows']]
        self.assertEqual(len(trials),a['trials'])
        self.assertTrue(all(r['seed']==52101 and r['speed'] not in GRIDS['interleaved'] for r in trials))
        for data,groups in [(b,[g for batch in b['batches'].values() for g in batch['rows']]),(c,c['rows'])]:
            rows = [r for group in groups for r in group]
            self.assertEqual(len(rows),data['trials'])
            for r in rows:
                self.assertLess(r['seed'],58101)
                self.assertGreaterEqual(r['rollback'],0)
                self.assertLessEqual(r['rear_early'],r['early'])

    def test_references(self):
        archive=read('../range/web.json')
        audit=read('web.json')
        self.assertEqual(audit['archive_sha256'],web_flow.sha(web_flow.BASE))
        self.assertEqual(audit['flow_sha256'],web_flow.sha(ROOT/'web-policy.json'))
        self.assertEqual(audit['stable'],archive['stable'])
        self.assertEqual(audit['stalled'],archive['stalled'])
        groups=audit['groups']
        self.assertEqual(set(groups),set(dict(web_flow.schedules())))
        self.assertEqual(sum(len(g['cases']) for g in groups.values()),490)
        for label,expected in web_flow.schedules():
            cases=groups[label]['cases']
            if label in archive['groups']:
                previous = [c['new'] for c in archive['groups'][label]['cases']]
                self.assertEqual(previous,[c['old'] for c in cases])
            for case,pair in zip(expected,cases,strict=True):
                self.assertEqual(pair['old']['layout'],pair['new']['layout'])
                for r in pair.values():
                    self.assertEqual(web_flow.key(r),case)
                    self.assertLessEqual(r['early'],r['lifted'])
                    self.assertLessEqual(r['lifted'],r['targets'])
            for arm in ('old','new'):
                self.assertEqual(summarize([c[arm] for c in cases]),groups[label]['stats']['total'][arm])

    def test_split_recovery(self):
        groups=read('web.json')['groups']
        for name,k,v in [('generalize',56123,.64),('variable',52124,.66)]:
            pair,=[r for r in groups[name]['cases'] if web_flow.key(r['new'])[:3]==('quad_split',k,v)]
            a,b=pair['old'],pair['new']
            self.assertTrue(b['stable'])
            self.assertLess(b['speed_rmse'],a['speed_rmse'])
            self.assertLess(b['pitch_deg'],a['pitch_deg'])
            self.assertGreaterEqual(b['early'],a['early'])
            if k==52124:
                self.assertLess(b['max_y_m'],a['max_y_m'])
                self.assertLess(b['time_s'],a['time_s'])
            else:
                self.assertEqual(a['terminal'],'stall')
                self.assertEqual(b['lifted'],12)

    def test_speed_grid(self):
        data=read('web-approach.json')
        self.assertEqual(data['flow_sha256'],web_flow.sha(ROOT/'web-policy.json'))
        self.assertEqual(data['approach_sha256'],web_flow.sha(ARCHIVE))
        previous=read('../range/web-approach.json')
        self.assertEqual(len({v for grid in GRIDS.values() for v in grid}),65)
        for name,grid in GRIDS.items():
            if name in previous:
                self.assertEqual([p['new'] for p in previous[name]],[p['old'] for p in data[name]])
            for v,p in zip(grid,data[name],strict=True):
                self.assertEqual(web_flow.key(p['new']),('quad_cross',52101,v,()))
                self.assertEqual(web_flow.key(p['old']),web_flow.key(p['new']))
                self.assertEqual(p['new']['layout'],p['old']['layout'])
                if v in ANCHORS:
                    self.assertEqual(p['old']['terminal'],'stall')
                    self.assertTrue(p['new']['stable'])
                    self.assertEqual(p['new']['lifted'],24)

    def test_other_terrain_and_cruise(self):
        terrain=read('terrain.json')
        for name,report in [('mac','sprint.json'),('web','web-speed.json')]:
            self.assertEqual(terrain['summary'][name],terrain_stats(terrain[name]))
            self.assertEqual(terrain['summary'][name]['identical'],17)
            self.assertEqual(terrain['summary'][name]['new'],17)
            run=read(report)
            fast,=[r for r in run['records'] if r['target_mps']==5]
            self.assertAlmostEqual(fast['cruise_mps'],5.,delta=.02)
            self.assertTrue(fast['stopped'])
            self.assertTrue(all(t['stopped'] and t['turn_entry_mps']<=1.05 for t in run['direction_changes']))

    def test_live_drive(self):
        ui=read('browser.json')
        cases=read('replay/metrics.json')['cases']
        routes={'quad_56123_split':'split23','quad_52124':'track24',
                **{f'quad_52101_{v}':f'speed{v}' for v in (6075,6175,6325)}}
        for platform in ('native','pages_live'):
            smoke=ui[platform]
            self.assertEqual({t['course'] for t in smoke['trials']},set(routes))
            self.assertEqual(smoke['stopped']['status'],'stopped')
            self.assertAlmostEqual(smoke['straight']['v'],5.,delta=.02)
            for t in smoke['trials']:
                row=cases[routes[t['course']]]['current']['audit']
                self.assertEqual(t['status'],'finish')
                self.assertGreaterEqual(t['x'],row['goal'])
                self.assertLess(t['peak'],12.)
