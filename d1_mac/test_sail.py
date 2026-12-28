"""Run on the recorded, locked Sail release. No simulation truth in JS input."""
import json
import subprocess
import unittest
from .sail_eval import digest,read,actor,matches,summary,layouts
from .sail_policy import ROOT,OLD,network,lanes,Sail
from .sail_data import SPLITS,generate
from .sail_world import build
from .arc_world import SEEDS
from .orbit_world import SEEDS as FIRST


class Release(unittest.TestCase):
    def test_isolation(self):
        seeds=[s for s,n in SPLITS.values()]
        self.assertEqual(len(set(seeds)),4)
        self.assertFalse(set(seeds)&(set(SEEDS.values())|set(FIRST.values())))
        seen=set()
        for split in ('history','legacy',*SPLITS):
            rows=list(layouts(split))
            if split in SPLITS:
                self.assertEqual(len(rows),SPLITS[split][1]*2)
                for l,r in zip(rows[::2],rows[1::2]):
                    for k in ('decision','sequence','speed','domain'):
                        self.assertEqual(l[k],r[k])
                    self.assertNotEqual(l['wings'],r['wings'])
            for r in rows:
                key=json.dumps((r['sequence'],r.get('wings'),r['domain']),sort_keys=True)
                self.assertNotIn(key,seen)
                seen.add(key)

    def test_oem(self):
        model=build(next(generate('train'))).model
        visual=[i for i in range(model.ngeom) if model.geom(i).name.startswith('visual_')]
        self.assertEqual(len(visual),22)
        self.assertEqual(len(set(model.geom_dataid[visual])),11)
        for i in visual:
            self.assertEqual(model.geom_group[i],2)
            self.assertEqual(model.geom_contype[i]|model.geom_conaffinity[i],0)

    def test_frozen_inputs(self):
        locked=read('lock')
        self.assertEqual(locked,digest())
        before=read('lock_pre_summary_fix')
        before['sail']['sail_eval.py']=locked['sail']['sail_eval.py']
        self.assertEqual(before,locked)
        for split in ('train','dev'):
            rows=[json.loads(line) for line in (ROOT/(split+'.jsonl')).read_text().splitlines()]
            self.assertEqual([g['scene'] for g in rows],list(generate(split)))
            for g in rows:
                k=g['scene']['decision']
                a,b=[r['events'][k] for r in g['runs']]
                self.assertEqual((a['a'],b['a']),(3,4))
                self.assertEqual(a['obs'],b['obs'])
                self.assertEqual(a['sweep'],b['sweep'])
                self.assertTrue(all(lanes(a['sweep'])))
        self.assertEqual(network()['samples'],336)

    def test_results(self):
        old={g['scene']['name']:g['runs']['arc'] for part in ('history','hold','shift')
             for g in json.loads((OLD/(part+'.json')).read_text())['rows']}
        for split in ('history','legacy','dev','blind','shift'):
            d=read(split)
            self.assertEqual(d['weights'],digest())
            rows=d['rows']
            self.assertEqual([g['scene'] for g in rows],list(layouts(split)))
            for g in rows:
                name=g['scene']['name']
                if split in ('history','legacy'):
                    self.assertEqual(g['runs']['arc'],old[name])
                for arm,src in g['reused'].items():
                    self.assertNotIn(arm,('early','free','sail','arc'))
                    self.assertEqual(g['runs'][arm],g['runs'][src])
                    self.assertTrue(matches(actor(arm),g['runs'][src]))
                for arm,r in g['runs'].items():
                    self.assertEqual(r['passed'],r['state']=='finish')
                    if r['passed']:
                        self.assertLess(abs(r['y']),.29)
                        self.assertGreaterEqual(r['end']['x'],g['scene']['sequence'][-1]['x']+2.95)
                    if arm!='arc':
                        self.assertTrue(matches(actor(arm),r))
            self.assertEqual(json.loads(json.dumps(summary(rows,split!='history'))),d['summary'])
        self.assertEqual(json.loads(json.dumps(summary(read('blind')['rows']+read('shift')['rows']))),read('combined'))

    def test_posthoc(self):
        from .sail_audit import sign_test
        rows=read('blind')['rows']+read('shift')['rows']
        cases=read('diagnosis')
        control=read('side_control')
        self.assertEqual(cases['weights'],digest())
        self.assertEqual(control['weights'],digest())
        pairs=[]
        failed={g['scene']['name']:g for g in rows if not g['runs']['sail']['passed']}
        self.assertEqual(list(failed),[r['name'] for r in cases['cases']])
        for r in cases['cases']:
            g=failed[r['name']]
            k=g['scene']['decision']
            a,b=g['runs']['sail']['events'][k],r['other']['events'][k]
            self.assertEqual(a['obs'],b['obs'])
            self.assertEqual(a['sweep'],b['sweep'])
            self.assertEqual(a['a']+b['a'],7)
            self.assertTrue(r['contacts'])
        for g,source in zip(rows,control['control'],strict=True):
            self.assertEqual(g['scene']['name'],source['name'])
            alt=g['runs'][source['source']] if 'source' in source else source['run']
            model=Sail()
            model.variant='matched'
            self.assertTrue(matches(model,alt))
            pairs.append(dict(runs=dict(sail=g['runs']['sail'],geometry=alt)))
        self.assertEqual(json.loads(json.dumps(summary(pairs)['geometry'])),control['stats'])
        counts=sign_test(rows,'rule')
        delta=abs(read('audit')['rule']['net_wins'])
        p=sum(n for x,n in counts.items() if abs(x)>=delta)/sum(counts.values())
        self.assertEqual(p,read('audit')['rule']['p_two_sided'])
        self.assertEqual((ROOT/'regression.json').read_bytes(),(OLD/'regression.json').read_bytes())

    def test_js(self):
        from .arc_policy import weights
        events=[e for split in ('history','legacy','dev','blind','shift') for g in read(split)['rows']
                for e in g['runs']['sail']['events'] if e['a']>=3]
        js="""import {readFileSync} from 'node:fs';
import {plan} from './sail_policy.js';
import {selectSide,pace} from './arc_policy.js';
const {net,arc,rows}=JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(rows.map(([o,s,t])=>{
 const a=plan(net,o,s,selectSide(arc,o,o.slice(19,23)));
 return [a.side+3,a.gate,t?(a.slow?2:pace(arc,...t)):null];
})));"""
        rows=[[e['obs'],e['sweep'],e.get('tail')] for e in events]
        result=subprocess.check_output(['node','--input-type=module','-e',js],
            input=json.dumps(dict(rows=rows,net=network(),arc=weights('arc'))),text=True,cwd=ROOT.parent.parent)
        self.assertEqual(json.loads(result),[[e['a'],e['gate'],e.get('return')] for e in events])


if __name__=='__main__':
    unittest.main()
