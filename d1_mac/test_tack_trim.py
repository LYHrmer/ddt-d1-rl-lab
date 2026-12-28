import json
import unittest
from .tack_trim_eval import base,read,digest,summary,affected
from .tack_trim import policy,CAPS,observation,select,eligible
from .tack_trim_fit import data
from .tack_funnel import funnel
from .tack_trim_data import difficult
from .tack_eval import OLD,jobs
from .tack_data import generate,SPLITS


class TrimTest(unittest.TestCase):
    def test_split(self):
        self.assertEqual(digest(),read('lock'))
        self.assertEqual(digest()['base'],base('lock'))
        self.assertEqual(policy()['caps'],list(CAPS))
        self.assertEqual(len(data('train')+data('funnel')),policy()['train']['n'])
        self.assertEqual(len(data('dev')),policy()['dev']['n'])
        scenes=list(funnel())+list(difficult())
        for key in SPLITS:
            scenes.extend(generate(key))
        for key in OLD:
            scenes.extend(row for row,_ in jobs(key))
        self.assertEqual(len(scenes),len(set(json.dumps([r['sequence'],r.get('wings'),r['domain']],sort_keys=True) for r in scenes)))
        self.assertEqual(policy()['promote'],read('dev')['summary']['tack']['passed']>base('dev')['summary']['tack']['passed'])

    def test_outcomes(self):
        for part in (*OLD,'dev','blind','shift'):
            d=read(part)
            self.assertEqual(d['weights'],read('lock'))
            self.assertEqual(d['summary'],json.loads(json.dumps(summary(d['rows'],part!='history'))))
            for g,b in zip(d['rows'],base(part)['rows'],strict=True):
                self.assertEqual(g['scene'],b['scene'])
                self.assertEqual(g['runs']['first'],b['runs']['tack'])
                self.assertEqual(g['runs']['reef'],b['runs']['reef'])
                for mode,r in g['runs'].items():
                    self.assertEqual(bool(g['contacts'][mode]),r['state']=='collision')
                    if mode in ('first','reef'):
                        continue
                    before=b['runs'][mode]
                    self.assertEqual(affected(before,mode),mode not in g['reused'])
                    if mode in g['reused']:
                        self.assertEqual(before,r)
                        self.assertEqual(b['contacts'][mode],g['contacts'][mode])
                    else:
                        self.assertTrue(any(e.get('trim') for e in r['events']))
                    for e in r['events']:
                        if e.get('joint') and 'tail' in e:
                            f=observation(e)
                            self.assertEqual(e.get('trim',0),select(f,mode) if eligible(f) else 0)
                    if r['passed']:
                        self.assertLess(abs(r['y']),.29)
                        self.assertGreaterEqual(r['end']['x'],g['scene']['sequence'][-1]['x']+2.95)
                        self.assertLessEqual(r['end']['t'],78)
        self.assertEqual(read('combined'),json.loads(json.dumps(summary(read('blind')['rows']+read('shift')['rows']))))
        self.assertEqual(read('audit')['combined']['routes'],192)

    def test_transfer(self):
        import subprocess
        from .tack_trim import ROOT
        events=[e for stage in ('dev',*OLD,'blind','shift') for g in read(stage)['rows']
                for e in g['runs']['tack']['events'] if e.get('joint') and 'tail' in e]
        self.assertTrue(events)
        js="""import fs from 'node:fs';
import {selectTrim} from './tack_trim.js';
const {net,events}=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(events.map(e=>{
 const [pos,yaw,vy,speed]=e.tail;
 return selectTrim(net,e.z,{side:e.a-3,a:e.amplitude,gate:e.gate,brake:e.brake},pos,vy,speed,yaw);
})));"""
        values=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],cwd=ROOT.parent.parent,
                          input=json.dumps(dict(net=policy(),events=events)),text=True))
        self.assertEqual(values,[e.get('trim',0) for e in events])
