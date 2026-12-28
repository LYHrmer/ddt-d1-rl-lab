"""Offline verification of the post-freeze evidence."""
import unittest
from collections import Counter
from .tack_trim_eval import read,digest
from .tack_trim import ROOT,ACTIONS,CAPS


class EvidenceTest(unittest.TestCase):
    def test_diagnostics(self):
        rows=read('regress')['rows']
        log=read('diagnostics')
        self.assertEqual(log['weights'],digest())
        failed={g['scene']['name'] for g in rows if not g['runs']['tack']['passed']}
        self.assertEqual(set(log['totals']),failed)
        for key in failed:
            cases=[r for r in log['rows'] if r['name']==key]
            self.assertEqual([(r['side'],r['k']) for r in cases],
                             [(s,k) for s in (0,1) for k in range(len(ACTIONS))])
            counts=Counter()
            for branch in cases:
                runs=branch['runs']
                self.assertEqual([r['arm'] for r in runs],list(range(len(CAPS))) if runs[0]['tail'] else [0])
                for r in runs:
                    self.assertEqual(r['tail'],runs[0]['tail'])
                    counts[r['state']]+=1
            self.assertEqual(log['totals'][key]['states'],counts)
            self.assertEqual(counts['finish'],len(log['totals'][key]['wins']))

    def test_history_replay(self):
        data=read('replay17')
        self.assertEqual(data['weights'],digest())
        expected={g['scene']['name']:g for g in read('regress')['rows']
                  if not all(g['runs'][k]['passed'] for k in ('tack','reef'))}
        self.assertEqual(len(data['rows']),17)
        for g in data['rows']:
            row=expected.pop(g['scene']['name'])
            self.assertEqual(row['scene'],g['scene'])
            for name,t in zip(('reef','tack'),g['tracks'],strict=True):
                r=row['runs'][name]
                self.assertEqual((name,r['state']),(t['policy'],t['state']))
                self.assertAlmostEqual(r['end']['joules'],t['batteryJ'],delta=1e-7)
                self.assertAlmostEqual(r['end']['t'],t['seconds'],delta=1e-7)
                self.assertAlmostEqual(r['end']['x'],t['endX'],delta=1e-7)
        self.assertFalse(expected)

    def test_platform(self):
        self.assertEqual((ROOT.parent/'tack/regression.json').read_bytes(),
                         (ROOT.parent/'reef/regression.json').read_bytes())
