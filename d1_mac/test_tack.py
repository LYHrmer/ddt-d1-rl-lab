import json
import unittest
import subprocess
from .tack_eval import read,digest,ROOT,matches,summary,jobs,archive,ARMS,OLD
from .tack_policy import weights,perceive,direction,option,ACTIONS
from .tack_data import generate,SPLITS
from .tack_fit import samples
import numpy as np


class TackTest(unittest.TestCase):
    def test_data(self):
        self.assertEqual(read('lock'),digest())
        self.assertEqual(archive('lock'),digest()['previous'])
        self.assertEqual(list(map(list,ACTIONS)),weights()['actions'])
        self.assertEqual(weights()['grid'],9720)
        for part in ('train','dev'):
            self.assertTrue(samples(part))
        with self.assertRaises(ValueError):
            samples('blind')
        seen=set()
        for part in (*OLD,*SPLITS):
            rows=list(generate(part)) if part in SPLITS else [r for r,_ in jobs(part)]
            if part in SPLITS and part!='train':
                self.assertEqual(len(rows),2*SPLITS[part][1])
                for a,b in zip(rows[::2],rows[1::2]):
                    for key in ('sequence','domain','speed','decision'):
                        self.assertEqual(a[key],b[key])
                    self.assertNotEqual(a['wings'],b['wings'])
            for r in rows:
                key=json.dumps([r['sequence'],r.get('wings'),r['domain']],sort_keys=True)
                self.assertNotIn(key,seen)
                seen.add(key)

    def test_transfer(self):
        d=read('dev')
        events=[e for g in d['rows'] for e in g['runs']['tack']['events'] if 'k' in e]
        self.check_js(events)

    def check_js(self,events):
        js="""import fs from 'node:fs';
import {direction,option,perceive,state} from './tack_policy.js';
const {net,events,cloud}=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify({scan:perceive(cloud,1.2,-.2),ids:events.map(e=>{
 const side=direction(e.obs,e.pre,net),z=e.z,sign=1-2*side;
 const s=state(e.obs,e.pre,e.mid,side,z[6],sign*(z[7]+z[3]),z[10],sign*z[8],sign*z[9]);
 return [side+3,option(s,net),s];
})}));"""
        points=np.random.default_rng(439).uniform([0,-2.3,-.32],[4.2,2.3,.15],(760,3))
        packet=dict(net=weights(),events=events,cloud=points.flatten().tolist())
        out=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],cwd=ROOT.parent.parent,
                                              input=json.dumps(packet),text=True))
        self.assertEqual(out['scan'],perceive(points,1.2,-.2))
        for e,(a,k,z) in zip(events,out['ids'],strict=True):
            self.assertEqual((a,k),(e['a'],e['k']))
            np.testing.assert_allclose(e['z'],z,rtol=0,atol=1.e-12)

    def test_logs(self):
        events=[]
        seal=read('lock')
        for part in (*OLD,'dev','blind','shift'):
            d=read(part)
            self.assertEqual(seal,d['weights'])
            rows=d['rows']
            self.assertEqual(json.loads(json.dumps(summary(rows,part!='history'))),d['summary'])
            for g,(scene,old) in zip(rows,jobs(part),strict=True):
                self.assertEqual(scene,g['scene'])
                self.assertFalse({'tack','reef'}&g['reused'].keys())
                if old:
                    self.assertEqual((g['runs']['reef'],g['contacts']['reef']),old)
                else:
                    self.assertEqual(set(ARMS),set(g['runs']))
                for arm,r in g['runs'].items():
                    self.assertEqual(bool(g['contacts'][arm]),r['state']=='collision')
                    self.assertEqual(r['passed'],r['state']=='finish')
                    if r['passed']:
                        self.assertLess(abs(r['y']),.29)
                        self.assertGreaterEqual(r['end']['x'],scene['sequence'][-1]['x']+2.95)
                        self.assertLessEqual(r['end']['t'],78.)
                    if arm!='reef':
                        self.assertTrue(matches(arm,r,arm))
                    if arm in g['reused']:
                        src=g['reused'][arm]
                        self.assertEqual(r,g['runs'][src])
                        self.assertEqual(g['contacts'][arm],g['contacts'][src])
                        self.assertTrue(matches(arm,r,src))
                events.extend(e for e in g['runs']['tack']['events'] if 'k' in e)
        self.check_js(events)
        combined=read('blind')['rows']+read('shift')['rows']
        self.assertEqual(read('combined'),json.loads(json.dumps(summary(combined))))
        self.assertEqual(read('audit')['combined']['routes'],192)
        a=read('audit')['regress']
        self.assertEqual(len(a['recovered'])+len(a['failed'])-len(a['lost']),14)
        for p,rows in read('failures').items():
            self.assertEqual(len(rows),sum(x['n']-x['passed'] for x in read(p)['summary'].values()))


if __name__=='__main__':
    unittest.main()
