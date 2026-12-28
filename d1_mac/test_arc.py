"""Run after the locked Arc and platform evaluations."""
import json
from pathlib import Path
import subprocess
import unittest
from .arc_policy import ROOT, PRIOR, Arc, weights
from .arc_eval import digest, actor, matches, summary, history
from .arc_world import generate, SEEDS
from .orbit_world import SEEDS as OLD


def read(part):
    return json.loads((ROOT/(part+'.json')).read_text())


class Study(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(len(set(SEEDS.values())|set(OLD.values())),len(SEEDS)+len(OLD))
        seen=set()
        for part in SEEDS:
            for row in generate(part):
                key=json.dumps([row['sequence'],row.get('wings'),row['domain']],sort_keys=True)
                if part!='tight' or row['probe']==3:
                    self.assertNotIn(key,seen)
                    seen.add(key)
            if part in ('trim','train','chain','tight'):
                rows=[json.loads(line) for line in (ROOT/(part+'.jsonl')).read_text().splitlines()]
                self.assertEqual([g['scene'] for g in rows],list(generate(part)))
                for g in rows:
                    runs=g['runs']
                    k=int(part=='chain')
                    if part=='trim':
                        self.assertEqual(runs[0]['approaches'][0]['state'],runs[1]['approaches'][0]['state'])
                    else:
                        obs=[r['events'][k]['obs'] for r in runs]
                        self.assertTrue(all(o==obs[0] and len(o)==26 for o in obs))
                        for r in runs:
                            self.assertEqual(r['events'][k]['a'],r['plan'][1])
        for part in ('dev','hold','shift'):
            rows=list(generate(part))
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a['domain'],b['domain'])
                self.assertEqual(a['sequence'],b['sequence'])
                self.assertEqual(a['speed'],b['speed'])
                self.assertNotEqual(a['wings'],b['wings'])

    def test_release(self):
        self.assertEqual(digest(),read('lock'))
        for split in ('dev','hold','shift','history'):
            d=read(split)
            self.assertEqual(d['weights'],digest())
            rows=d['rows']
            self.assertEqual([g['scene'] for g in rows],list(history() if split=='history' else generate(split)))
            for g in rows:
                self.assertFalse({'orbit','arc'}.intersection(g['reused']))
                for arm,src in g['reused'].items():
                    self.assertEqual(g['runs'][arm],g['runs'][src])
                    self.assertTrue(matches(actor(arm),g['runs'][src]))
                for r in g['runs'].values():
                    if r['passed']:
                        self.assertLess(abs(r['y']),.29)
                        self.assertGreaterEqual(r['end']['x'],g['scene']['sequence'][-1]['x']+2.95)
                    self.assertEqual(r['passed'],r['state']=='finish')
            self.assertEqual(json.loads(json.dumps(summary(rows,split!='history'))),d['summary'])
        self.assertEqual(json.loads(json.dumps(summary(read('hold')['rows']+read('shift')['rows']))),read('combined'))
        old=[g['runs']['learned'] for s in ('test','novel') for g in json.loads((PRIOR/(s+'.json')).read_text())['rows']]
        for g,o in zip(read('history')['rows'],old,strict=True):
            for k in ('end','state','options'):
                self.assertEqual(g['runs']['orbit'][k],o[k])

    def test_web_parity(self):
        rows=[g['runs']['arc'] for part in ('dev','hold','shift','history') for g in read(part)['rows']]
        js="""import {readFileSync} from 'node:fs';
import {align,selectSide,pace} from './arc_policy.js';
import {values} from './orbit_policy.js';
const {rows,net,prior}=JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(rows.map(r=>[
  r.approaches.map(e=>align(net,...e.state)),
  r.events.map(e=>{
    const q=values(e.obs.slice(0,19),prior),a=q.indexOf(Math.max(...q));
    return a===3?3+selectSide(net,e.obs,e.obs.slice(19,23)):a;
  }),
  r.events.filter(e=>e.tail).map(e=>pace(net,...e.tail))
])));"""
        packet=json.dumps(dict(net=weights('arc'),prior=json.loads((PRIOR/'policy.json').read_text()),rows=rows))
        result=subprocess.check_output(['node','--input-type=module','-e',js],input=packet,
                                       text=True,cwd=Path(__file__).parent)
        for r,(a,b,c) in zip(rows,json.loads(result),strict=True):
            self.assertEqual(a,[e['align'] for e in r['approaches']])
            self.assertEqual(b,r['options'])
            self.assertEqual(c,[e['return'] for e in r['events'] if 'tail' in e])

    def test_platform(self):
        d=read('regression')
        self.assertEqual(d['weights'],digest())
        for engine in ('native','wasm'):
            data=d[engine]
            self.assertEqual(len(data['fixed']['rows']),40)
            self.assertEqual(len(data['sweep']['rows']),48)
            self.assertEqual(data['crowd']['n'],100)
            self.assertEqual(data['sprint'][-1]['target_mps'],5)
            self.assertEqual(sum(len(r['rows']) for r in data['jump'].values()),183 if engine=='native' else 24)
        self.assertEqual(len(d['ramps']['rows']),384)
        self.assertEqual(len(d['circuit']['rows']),48)
