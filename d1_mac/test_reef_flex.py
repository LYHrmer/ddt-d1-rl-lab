import json
import subprocess
import unittest
from .reef_flex_eval import ROOT,read,digest,base,matches,summary
from .reef_flex import model,PROFILES
from .reef_policy import weights


class FlexStudy(unittest.TestCase):
    def test_logs(self):
        seal=digest()
        self.assertEqual(seal,read('lock'))
        self.assertEqual(seal['base'],base('lock'))
        for split in ('history','legacy','regress','dev','blind','shift'):
            d=read(split)
            self.assertEqual(seal,d['weights'])
            self.assertEqual(d['summary'],json.loads(json.dumps(summary(d['rows'],split!='history'))))
            for g,b in zip(d['rows'],base(split)['rows'],strict=True):
                self.assertEqual(g['scene'],b['scene'])
                self.assertEqual(g['runs']['base'],b['runs']['reef'])
                self.assertEqual(g['runs']['sail'],b['runs']['sail'])
                for arm,r in g['runs'].items():
                    self.assertEqual(r['state']=='collision',bool(g['contacts'][arm]))
                    if arm not in ('sail','base'):
                        self.assertTrue(matches(arm,r))
                    if r['passed']:
                        self.assertLess(abs(r['y']),.29)
                        self.assertGreaterEqual(r['end']['x'],g['scene']['sequence'][-1]['x']+2.95)
                        self.assertLessEqual(r['end']['t'],78.)
                for arm,src in g['reused'].items():
                    r=b['runs'][src[6:]] if src.startswith('first/') else g['runs'][src]
                    self.assertTrue(matches(arm,r))
                    self.assertEqual(r['end'],g['runs'][arm]['end'])
        rows=read('blind')['rows']+read('shift')['rows']
        self.assertEqual(read('combined'),json.loads(json.dumps(summary(rows))))
        self.assertEqual(read('audit')['regress']['all']['n'],70)
        self.assertEqual(read('audit')['regress']['camera']['n'],45)
        self.assertEqual(read('legacy_correction')['summary']['sail']['camera_first'],0)

    def test_transfer(self):
        rows=[e for part in ('history','legacy','regress','dev','blind','shift') for g in read(part)['rows']
              for e in g['runs']['reef']['events'] if e['a']>=3]
        js="""import {readFileSync} from 'node:fs';
import {select,flex} from './reef_policy.js';
const {first,last,rows}=JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(rows.map(([o,s,w])=>flex(last,o,s,w,o[25],select(first,o,s,w)))));"""
        packet=dict(first=weights(),last=model(),rows=[[e['obs'],e['sweep'],e['wall']] for e in rows])
        result=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],
            cwd=ROOT.parent.parent,input=json.dumps(packet),text=True))
        for choice,e in zip(result,rows,strict=True):
            if e['profile'] is None:
                self.assertIsNone(choice)
            else:
                self.assertEqual([choice['side']+3,choice['k'],choice['a'],choice['gate'],choice['v']],
                                 [e['a'],e['profile'],e['amplitude'],e['gate'],PROFILES[e['profile']][2]])


if __name__=='__main__':
    unittest.main()
