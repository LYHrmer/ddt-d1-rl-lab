"""Cross-check native and WASM results, trial identity, holdout and actuator traces."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from .traction_audit import FRESH, checks, summarize
from .traction_policy import load
from .quad_audit import FINAL
from .quad_world import COURSES


ROOT=Path(__file__).parent/'results/traction'


def read(file):
    return json.loads((ROOT/file).read_text())


class FrozenTrials(unittest.TestCase):
    def test_samples_and_selection(self):
        for folder in ('fit','refine'):
            path=ROOT/folder
            fit=read(folder+'/fit.json')
            for key,file in [('train','train.csv'),('selection','validation.csv')]:
                with (path/file).open(newline='') as f:
                    records=list(csv.DictReader(f))
                self.assertEqual(len(records),fit[key])
                self.assertTrue(set(FRESH).isdisjoint(int(row['seed']) for row in records))
            with np.load(path/'search.npz',allow_pickle=False) as archive:
                self.assertEqual(archive['weights'].shape,(5,12,15))
                np.testing.assert_array_equal(archive['options'][fit['chosen']['member']],load(path/'policy.json'))
                if folder=='refine':
                    np.testing.assert_array_equal(load(path/'policy.json'),load(ROOT/'policy.json'))
                    self.assertTrue(any(np.array_equal(v,load(ROOT/'web-policy.json')) for v in archive['options']))

    def test_reports(self):
        for platform,filename in [('native','audit.json'),('web','web.json')]:
            data=read(filename)
            path=ROOT/('policy.json' if platform=='native' else 'web-policy.json')
            self.assertEqual(data['traction_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
            for group,seeds in [('default',[0]),('independent',FRESH),('regression',FINAL)]:
                batch=data['groups'][group]
                cases=batch['cases']
                self.assertEqual(len(cases),len(seeds)*len(COURSES))
                self.assertEqual({(c['old']['seed'],c['old']['name']) for c in cases},
                                 {(k,name) for k in seeds for name in COURSES})
                for c in cases:
                    self.assertEqual(len({r['layout'] for r in c.values()}),1)
                    self.assertEqual(c['old']['rear_updates'],0)
                    if 'no_contact' in c:
                        self.assertEqual(c['no_contact']['rear_updates'],0)
                    for row in c.values():
                        self.assertLessEqual(row['early'],row['lifted'])
                        self.assertLessEqual(row['lifted'],row['targets'])
                for arm in cases[0]:
                    self.assertEqual(summarize([c[arm] for c in cases]),batch['stats']['total'][arm])
                if group=='regression':
                    stress=next(c for c in cases if c['new']['name']=='quad_cross' and c['new']['seed']==44112)
                    self.assertTrue(stress['new']['stable'])
                    self.assertGreater(stress['new']['rear_updates'],0)
                    if platform=='native':
                        replay=read('replay/metrics.json')
                        effect=read('effect.json')
                        for k,v in checks().items():
                            self.assertEqual(data[k],v)
                            self.assertEqual(replay[k],v)
                            self.assertEqual(effect[k],v)
                        self.assertEqual(stress['new'],replay['current']['audit'])
                        self.assertEqual(stress['old'],replay['previous']['audit'])
                        self.assertEqual(stress['no_contact'],effect['rows']['neither'])
                        self.assertEqual(stress['new'],effect['rows']['both'])
                        self.assertGreater(effect['shadow']['max_change_rad'],.001)

    def test_cruise_and_handoffs(self):
        for name in ('sprint.json','web-speed.json'):
            data=read(name)
            self.assertEqual([r['target_mps'] for r in data['records']],[2.2,2.3,3.,4.,5.])
            for r in data['records']:
                self.assertAlmostEqual(r['target_mps'],r['cruise_mps'],delta=.02)
                self.assertLess(abs(r['final_mps']),.05)
            self.assertEqual(len(data['direction_changes']),8)
            for r in data['direction_changes']:
                self.assertLessEqual(r['turn_entry_mps'],1.05)
                self.assertTrue(r['stopped'])
        self.assertTrue(read('regression.json')['all_matched'])
