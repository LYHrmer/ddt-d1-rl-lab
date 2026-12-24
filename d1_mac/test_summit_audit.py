"""Regression checks for paired gate, load-transfer and course scoring."""
import json
import unittest

from . import summit_audit as audit


class SummitAuditTests(unittest.TestCase):
    def test_layout_counts_and_hard_cases(self):
        groups = dict(audit.groups())
        tasks = audit.schedule()
        self.assertEqual(len(tasks), 251)
        self.assertEqual(len(set(tasks)), len(tasks))
        known = {task[1] for k in audit.HISTORICAL for task in groups[k]}
        independent = {task[1] for task in groups['independent_80']}
        self.assertEqual(len(known), 64)
        self.assertEqual(independent, set(range(32101, 32133)))
        self.assertTrue(known.isdisjoint(independent))
        self.assertTrue(known.issuperset(audit.KEY_CASES))
        for route in audit.COURSES:
            self.assertEqual(len(groups[route]), 5)
        for log in audit.training_layouts().values():
            self.assertEqual(log['independent'], [])

    def test_missing_axle_load_is_not_a_zero_duration(self):
        raw = [dict(front_loaded_ms=100, rear_loaded_ms=v, front_support_ms=20,
                    rear_support_ms=54) for v in (602, 540, 610, None)]
        r = audit.measurements({}, raw)
        self.assertEqual(r['transfer_ms'], [502, 440, 510, None])
        self.assertEqual(r['front_support_ms'], [20]*4)
        self.assertEqual(audit.measurements({})['transfer_ms'], [None]*4)

    def test_compare_includes_third_obstacle_and_20_ms_air_threshold(self):
        base = json.loads(audit.previous.OUTPUT.read_text())['demo']['default']['new']
        base.update(box_mps=[1.2, 1.1, .97], min_gap_mm=[240., 245., 201.])
        before = audit.measurements(base)
        after = audit.measurements(base, gate=.85)
        after['rear_command_air_ms'] = [80, 80, 80, 20]
        before['rear_command_air_ms'] = [80, 80, 80, 18]
        before.update(active_pass=False, active=3, active_by_step=[1,1,1,0])
        paired = audit.compare([dict(old=before, new=after)])
        self.assertEqual(paired['old']['mean_box_mps'], [1.2, 1.1, .97])
        self.assertEqual(paired['old']['min_gap_mm'], 201.)
        self.assertEqual(paired['old']['last_rear_active'], 0)
        self.assertEqual(paired['new']['last_rear_active'], 1)
        self.assertEqual(paired['new']['gated'], 1)
        self.assertIsNone(paired['old']['mean_last_transfer_ms'])
        self.assertEqual(paired['gained_active_pass'], [0])
        json.dumps(paired, allow_nan=False)

    def test_ignore_missing_load_columns_but_detect_small_gate_leaks(self):
        before = audit.measurements(dict(peak_pitch_deg=15.))
        after = dict(before, transfer_ms=[492, 520, 566, 490])
        self.assertFalse(audit.changes(dict(old=before, new=after)))
        after['peak_pitch_deg'] += 1.e-8
        self.assertTrue(audit.changes(dict(old=before, new=after)))

    def test_reject_wrong_weights(self):
        with self.assertRaisesRegex(ValueError, 'weights'):
            audit.validate(dict(policy={}), False)


class SummitReleaseTests(unittest.TestCase):
    def test_published_pairs_and_replays(self):
        folder=audit.OUTPUT.parent
        result=json.loads(audit.OUTPUT.read_text())
        self.assertEqual(result['summit_sha256'],audit.digest(folder/'policy.json'))
        self.assertEqual(len(result['layout_overlap']),11)
        self.assertTrue(all(not item['independent'] for item in result['layout_overlap'].values()))
        layouts=set()
        for name,design in audit.groups():
            rows=result['cases'][name]['episodes']
            for (_,seed,mm,overlap),pair in zip(design,rows,strict=True):
                old,new=pair['old'],pair['new']
                self.assertEqual(old['layout_sha256'],new['layout_sha256'])
                layouts.add(new['layout_sha256'])
                self.assertEqual((new['seed'],new['rise_m'],new['overlap']),(seed,mm/1000,overlap))
                self.assertTrue(new['active_pass'] and new['supported_pass'])
                if mm < 80:
                    self.assertEqual(new['gate_peak'],0.)
                    self.assertFalse(audit.changes(pair))
        self.assertEqual(len(layouts),251)
        for suffix in ('','-28837','-trail'):
            record=json.loads((folder/'replay'/f'metrics{suffix}.json').read_text())
            self.assertEqual(record['summit_sha256'],result['summit_sha256'])
            self.assertEqual(record['recovery_sha256'],result['recovery_sha256'])

    def test_wasm_release(self):
        folder=audit.OUTPUT.parent
        result=json.loads((folder/'web.json').read_text())
        self.assertEqual(result['policy'],json.loads((folder/'web-policy.json').read_text()))
        self.assertEqual(result['input_sha256'],audit.digest(folder/'web-input.json'))
        for name in ('fusion_trail','fusion_ridge'):
            cases=result['cases'][name]
            self.assertEqual(len(cases['episodes']),5)
            self.assertEqual(cases['summary']['after']['active_pass'],5)
        rows=result['cases']['independent_80']['episodes']
        self.assertEqual(len(rows),16)
        self.assertEqual([r['id'] for r in rows if not r['after']['passed']],['32115-8'])
