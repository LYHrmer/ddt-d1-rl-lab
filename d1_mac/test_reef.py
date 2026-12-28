"""Recorded release tests. Run after reef_eval and reef_audit."""
import json
import subprocess
import unittest
from .reef_eval import read,ROOT,digest,jobs,summary,matches,actor,old
from .reef_policy import weights,PROFILES,gate
from .reef_data import generate,SPLITS
from .sail_data import SPLITS as PRIOR
from .reef_audit import sign_test


def canonical(x):
    return json.loads(json.dumps(x))


class Joint(unittest.TestCase):
    def test_splits(self):
        keys=[s for s,_ in [*SPLITS.values(),*PRIOR.values()]]
        self.assertEqual(len(set(keys)),len(keys))
        seen=set()
        for part in ('history','legacy','regress',*SPLITS):
            rows=[r for r,_ in jobs(part)]
            if part in SPLITS and part!='train':
                self.assertEqual(len(rows),2*SPLITS[part][1])
                for l,r in zip(rows[::2],rows[1::2]):
                    for k in ('decision','speed','sequence','domain'):
                        self.assertEqual(l[k],r[k])
                    self.assertNotEqual(l['wings'],r['wings'])
            for r in rows:
                key=json.dumps((r['sequence'],r.get('wings'),r['domain']),sort_keys=True)
                self.assertNotIn(key,seen)
                seen.add(key)

    def test_branches(self):
        for part in ('train','dev'):
            group=[json.loads(line) for line in (ROOT/(part+'.jsonl')).read_text().splitlines()]
            self.assertEqual([g['scene'] for g in group],list(generate(part)))
            for g in group:
                k=g['scene']['decision']
                self.assertEqual(len(g['runs']),16)
                f=g['runs'][0]['events'][k]
                for i,r in enumerate(g['runs']):
                    e=r['events'][k]
                    for key in ('obs','sweep','wall','x','t','joules'):
                        self.assertEqual(f[key],e[key])
                    self.assertEqual(i,(e['a']-3)*8+e['profile'])
                    self.assertEqual(e['gate'],gate(e['obs'],e['sweep'],i%8))
                    if 'return' in e:
                        self.assertEqual(e['return'],PROFILES[i%8][2])

    def test_grading(self):
        frozen=digest()
        self.assertEqual(read('lock'),frozen)
        self.assertEqual(frozen['sail'],old('lock'))
        for split in ('history','legacy','regress','dev','blind','shift'):
            data=read(split)
            self.assertEqual(data['weights'],frozen)
            rows=data['rows']
            self.assertEqual(canonical(summary(rows,split!='history')),data['summary'])
            for g,(row,prior) in zip(rows,jobs(split),strict=True):
                self.assertEqual(g['scene'],row)
                if prior:
                    self.assertEqual(g['runs']['sail'],prior[0])
                self.assertFalse({'reef','sail'}&g['reused'].keys())
                for k,src in g['reused'].items():
                    self.assertEqual(g['runs'][k],g['runs'][src])
                    self.assertTrue(matches(actor(k),g['runs'][src]))
                for arm,r in g['runs'].items():
                    self.assertEqual(r['passed'],r['state']=='finish')
                    if r['passed']:
                        self.assertLess(abs(r['y']),.29)
                        self.assertGreaterEqual(r['end']['x'],row['sequence'][-1]['x']+2.95)
                        self.assertLessEqual(r['end']['t'],78)
                    if arm!='sail':
                        self.assertTrue(matches(actor(arm),r))
                    if r['state']=='collision':
                        self.assertTrue(g['contacts'][arm])
        merged=read('blind')['rows']+read('shift')['rows']
        self.assertEqual(read('combined'),canonical(summary(merged)))
        self.assertEqual(sign_test(merged,'rule'),read('audit')['combined']['rule']['p'])
        self.assertEqual(len(read('failures')['regress']),70+296-read('regress')['summary']['reef']['passed'])

    def test_js(self):
        rows=[e for part in ('history','legacy','regress','dev','blind','shift') for g in read(part)['rows']
              for e in g['runs']['reef']['events'] if e['a']>=3]
        js="""import {readFileSync} from 'node:fs';
import {select} from './reef_policy.js';
const {net,events}=JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(events.map(([o,s,w])=>select(net,o,s,w))));"""
        data=dict(net=weights(),events=[[e['obs'],e['sweep'],e['wall']] for e in rows])
        result=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],
            cwd=ROOT.parent.parent,input=json.dumps(data),text=True))
        for choice,e in zip(result,rows,strict=True):
            if e['profile'] is None:
                self.assertIsNone(choice)
            else:
                self.assertEqual((choice['side']+3,choice['k'],choice['gate']),(e['a'],e['profile'],e['gate']))
                self.assertEqual(choice['v'],PROFILES[e['profile']][2])
                self.assertEqual(choice['a'],PROFILES[e['profile']][0])

    def test_platform(self):
        self.assertEqual((ROOT/'regression.json').read_bytes(),(ROOT.parent/'sail/regression.json').read_bytes())


if __name__=='__main__':
    unittest.main()
