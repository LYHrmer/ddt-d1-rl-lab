"""Release checks for the four-action optical crossing study."""
from pathlib import Path
import json
import subprocess
import unittest
import numpy as np
from .orbit_policy import ROOT,model,values
from .orbit_fit import transitions
from .orbit_eval import ARMS,SIZES,actor,fingerprint,summary
from .orbit_world import generate,SEEDS


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


class OrbitStudy(unittest.TestCase):
    def test_matched_samples(self):
        train=read('training')
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        self.assertEqual([r['scene'] for r in train],list(generate('train',240))+
                         list(generate('pair',72))+list(generate('hard',144)))
        for group in train:
            k=len(group['prefix'])
            decisions=[r['events'][k] for r in group['results']]
            self.assertEqual([e['a'] for e in decisions],[0,1,2,3])
            for e in decisions:
                self.assertEqual(e['obs'],decisions[0]['obs'])
                self.assertEqual(len(e['obs']),19)
                self.assertTrue(np.isfinite(e['obs']).all())
        data=transitions(train)
        self.assertEqual(len(data),model()['transitions'])
        self.assertEqual(sum(t[-1] is not None for t in data),72)
        self.assertEqual(read('short')['discount'],0)
        self.assertEqual(read('blind')['mask'],list(range(6)))
        self.assertEqual(read('base')['transitions'],1320)

    def test_held_out(self):
        weights=fingerprint()
        records=[]
        for stage in ('test','novel'):
            group=read(stage)
            self.assertEqual(group['weights'],weights)
            rows=group['rows']
            self.assertEqual([r['scene'] for r in rows],list(generate(stage,SIZES[stage])))
            for row in rows:
                self.assertEqual(set(row['runs']),set(ARMS))
                for name,source in row['reused'].items():
                    self.assertNotIn(name,('sense','learned'))
                    run=row['runs'][name]
                    self.assertEqual(run,row['runs'][source])
                    self.assertEqual(run['options'],[int(actor(name)(e['obs'])) for e in run['events']])
            records.extend(rows)
        self.assertEqual(json.loads(json.dumps(summary(records))),read('combined'))
        regression=read('regression')
        self.assertEqual(regression['weights'],weights)
        self.assertEqual(regression['unchanged_after_guard'],[g['scene']['name'] for g in records])
        for engine in ('native','wasm'):
            d=regression[engine]
            self.assertEqual(len(d['fixed']['rows']),40)
            self.assertEqual(d['crowd']['n'],100)
            self.assertEqual(d['sprint'][-1]['target_mps'],5)
            self.assertEqual(d['jump'][engine+'_eval']['current']['total'],24)
        self.assertEqual(len(regression['ramps']['rows']),384)
        self.assertEqual(len(regression['circuit']['rows']),48)

    def test_js_values(self):
        obs=[e['obs'] for stage in ('test','novel') for g in read(stage)['rows']
             for e in g['runs']['learned']['events']]
        self.assertEqual(len(obs),216)
        js="""import {readFileSync} from 'node:fs';
import {values} from './orbit_policy.js';
const {obs,net}=JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(obs.map(x=>values(x,net))));"""
        packet=json.dumps(dict(obs=obs,net=model()))
        result=subprocess.check_output(['node','--input-type=module','-e',js],
                       input=packet,cwd=Path(__file__).parent,text=True)
        q=values(obs,model())
        np.testing.assert_allclose(q,json.loads(result),rtol=1.e-10,atol=1.e-10)
        chosen=[i for stage in ('test','novel') for g in read(stage)['rows']
                for i in g['runs']['learned']['options']]
        self.assertEqual(q.argmax(1).tolist(),chosen)
        self.assertEqual(set(chosen),set(range(4)))


if __name__=='__main__':
    unittest.main()
