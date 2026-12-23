"""Protect paired evaluation from stale weights, incompatible hosts and malformed references."""
import unittest
from unittest.mock import patch

from . import efficient_reference as ref


class ReferenceTests(unittest.TestCase):
    def test_cases_and_checks(self):
        specs = {(m['suite'],m['case']):m for m in ref.cases()}
        self.assertEqual(len(specs),484)
        self.assertEqual(list(specs.values())[:480],list(ref.confidence_holdout.cases()))
        for key in ref.HISTORY:
            self.assertEqual(specs[key],ref.confidence_audit.get_case(*key))
        self.assertEqual(len(set(ref.CHECKS)),12)
        self.assertTrue(set(ref.HISTORY)<=set(ref.CHECKS))
        self.assertEqual({specs[k]['split'] for k in ref.CHECKS},{'low','mid','fast','focus'})
        self.assertEqual({specs[k]['seed'] for k in ref.CHECKS},{41,42,43})
        self.assertEqual({s for s,i in ref.CHECKS},{s for s,i in specs})

    def test_all_reference_records_and_live_replay(self):
        cache,info = ref.archives()
        if not info['compatible']:
            self.assertFalse(cache)
            self.assertEqual(info['verified'],0)
            self.skipTest(info['reason'])
        self.assertEqual(info['verified'],484)
        self.assertEqual(ref.digest(ref.BASELINE),info['baseline_sha256'])
        specs = {(m['suite'],m['case']):m for m in ref.cases()}
        self.assertEqual(set(cache),set(specs))
        for key,(row,steps,progress) in cache.items():
            self.assertEqual(len(steps),4)
            for record in [row,*steps,progress]:
                self.assertEqual(record['mode'],'before')
                for k,v in specs[key].items():
                    self.assertEqual(record[k],v)
        self.assertTrue(cache['combined',6570][0]['stalled'])
        self.assertFalse(cache['depth',6559][0]['active_pass'])
        for key in [('combined',6570),('prior_combined',6350)]:
            self.assertEqual(cache[key],ref.robust_audit.measure((ref.BASELINE,'before',specs[key])))

    def test_mismatch_cannot_return_partial_cache(self):
        with patch.object(ref.platform,'machine',return_value='different'):
            cache,info = ref.archives()
            self.assertFalse(cache)
            self.assertFalse(info['compatible'])
            self.assertIn('architecture',info['reason'])
        _,info = ref.archives()
        if not info['compatible']:
            self.skipTest(info['reason'])
        for changed,reason in [
                (patch.object(ref,'WEIGHT_SHA','stale'),'weights'),
                (patch.object(ref,'INPUT_SHA','stale'),'ATEC'),
                (patch.object(ref.mj,'__version__','unknown'),'numerical'),
                (patch.dict(ref.TABLE_SHA,{'audit':'stale'}),'checksum')]:
            with changed:
                cache,info = ref.archives()
                self.assertFalse(cache)
                self.assertEqual(info['verified'],0)
                self.assertFalse(info['compatible'])
                self.assertIn(reason,info['reason'])

    def test_identity_and_coverage(self):
        data = {f:(ref.ROOT/'holdout'/f).read_bytes() for f in ref.FILES[:3]}
        m = next(ref.cases())
        key = m['suite'],m['case']
        with self.assertRaisesRegex(ValueError,'sensor_seed'):
            ref._load_table(data,{key:dict(m,sensor_seed=m['sensor_seed']+1)})
        rows = data['progress.csv'].splitlines(keepends=True)
        extra = next(r for r in rows if r.startswith(b'clean,6556,') and b',after,' in r)
        data['progress.csv'] += extra
        with self.assertRaisesRegex(ValueError,'duplicate'):
            ref._load_table(data,{key:m})


if __name__=='__main__':
    unittest.main()
