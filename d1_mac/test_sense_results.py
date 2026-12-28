"""Integrity checks for the locked P0 evaluation files, without re-training."""
import json
import unittest
from collections import Counter
import numpy as np
from .sense_eval import check_splits,groups,read
from .grip_sense import ROOT,load,signatures


def artifact(key):
    return json.loads((ROOT/(key+'.json')).read_text())


class Results(unittest.TestCase):
    def test_disjoint_data(self):
        self.assertEqual(check_splits(),703)
        fit=artifact('fit')
        episodes=fit['episodes']
        self.assertEqual(sum(r['count'] for r in episodes),fit['train']+fit['test'])
        self.assertEqual(sum(r['stage']=='calibration' for r in episodes),40)
        test={r['name'] for r in read('blind')+read('confirm')}
        self.assertTrue(test.isdisjoint(r['name'] for r in episodes))
        self.assertTrue(test.isdisjoint(k for g in artifact('training')['history'] for k in g['cases']))

    def test_selection_and_replay(self):
        best=max(artifact('selection')['board'],key=lambda r:r['score'])
        self.assertEqual(best['dev']['params'],load())
        for stage in ('hard','near'):
            records=read(stage)
            self.assertEqual(best[stage]['passed'],sum(r['current']['passed'] for r in records))
            self.assertEqual(best[stage]['active4'],sum(r['current']['passed'] and
                                                      r['current']['active_steps']==4 for r in records))

    def test_scores(self):
        rows=read('blind')+read('confirm')
        for r in rows:
            self.assertEqual(sum(r['options'].values())*4,r['force_error']['samples'])
            self.assertIn('stairs',r['options'])
            self.assertTrue(np.isfinite(r['new_force']).all())
        frozen=artifact('pooled')
        self.assertEqual(frozen['weights'],signatures())
        self.assertEqual(groups(rows),frozen['groups'])
        untuned=artifact('untuned')
        self.assertEqual(untuned['weights'],signatures())
        self.assertEqual([r['previous'] for r in read('blind')],[r['previous'] for r in untuned['rows']])

    def test_circuit(self):
        data=artifact('circuit')
        self.assertEqual(data['weights'],signatures())
        pairs=Counter((r['layout'],r['speed']) for r in data['rows'])
        self.assertEqual(len(pairs),48)
        self.assertEqual(set(pairs.values()),{2})
        for r in data['rows']:
            if r['completed'] and r['policy']=='sense':
                self.assertGreater(r['flight_ms'],0)
                self.assertTrue({'jump','avoid','stairs'}.issubset(r['options']))


if __name__=='__main__':
    unittest.main()
