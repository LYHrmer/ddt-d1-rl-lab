"""Checks independent of performance thresholds and JavaScript porting tests."""
import unittest
import numpy as np
from .forge_eval import check,read,actor,ARMS,SETS
from .forge_policy import Forge
from .forge_course import SEEDS,COUNTS,courses
from .forge_eval import simulate
from .flux_trial import demo
from .span_stop import stopped

class ForgeAudit(unittest.TestCase):
    def test_seal(self):
        check()
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        self.assertEqual(len(ARMS),28)
        from .forge_refine import actor as refined,candidates,SEEDS as runs
        from .forge_power import deploy,options
        self.assertEqual(actor('forge'),deploy(options()[read('traction')['chosen']]))
        self.assertFalse({'actions','heads','blend','smooth','option'}&set(actor('forge')))
        for key in ['development','selection','traction']:
            for rows in read(key)['rows'].values():
                self.assertEqual(len(rows),160)
                self.assertTrue(all(r['name'].startswith(('forge_dev','forge_inspect','forge_stop_dev')) for r in rows))
        from .forge_audit import audit
        self.assertEqual(read('reconstruction'),[audit(seed) for seed in runs])
        names={r['name'] for r in read('identification')['train']}
        self.assertFalse(names.intersection(r['name'] for r in read('identification')['validation']))
        for i,seed in enumerate(runs):
            self.assertEqual(len(read('refine_'+str(seed))),24)
            self.assertEqual(actor('wheel'+str(i)),deploy(options()[str(seed)]))
            self.assertEqual(actor('seed'+str(i)),refined(candidates()[str(seed)]))

    def test_direct_decoder(self):
        from unittest.mock import patch
        with patch('d1_mac.forge_policy.feedback',side_effect=AssertionError('old motor called')):
            r=simulate(demo(),'forge')
        self.assertGreater(r['steps'],0)

    def test_no_template(self):
        from unittest.mock import patch
        from .flux_policy import Flux
        from .kite_policy import Kite
        from .apex_policy import Apex
        from .keel_policy import Keel
        def forbidden(*args):raise AssertionError('template, old trigger or Apex choice')
        with patch.object(Flux,'advance_phase',forbidden),patch.object(Kite,'horizon',forbidden), \
             patch.object(Keel,'observe',forbidden),patch.object(Apex,'decide',forbidden):
            r=simulate(demo(),'forge')
        self.assertGreater(r['steps'],0)
        self.assertGreater(r['agency']['wait'],0)
        self.assertGreater(r['agency']['carry'],0)

    def test_split(self):
        check()
        seen=set()
        for key in SEEDS:
            rows=list(courses(key))
            self.assertEqual(len(rows),COUNTS[key])
            for s in rows:
                token=(s['sequence'][0]['x'],s['speed'],s['noise'])
                self.assertNotIn(token,seen)
                seen.add(token)
            if key in SETS:self.assertEqual(rows,[r['scene'] for r in read(key)['rows']])

    def test_memory(self):
        taps=[];held=[]
        def capture(s,a,first):
            if first:held.append(a)
            else:taps.append((a.tick,a.start,np.linalg.norm(a.route_h)))
        result=simulate(demo(),'forge',trace=capture)
        self.assertEqual(result['agency']['packets'],len(taps))
        self.assertEqual(len(result['actions']),3)
        self.assertTrue(result['fast'])
        for event in result['actions']:
            i=round(event['t']*50)
            self.assertGreater(taps[i][2],0.)
            self.assertGreater(taps[i+event['duration']][2],0.)
        self.assertGreater(np.linalg.norm(held[0].memory2),0.)
        for row in held[0].effects:
            z=np.array(row[2:])*np.tile([.22,.36,10.],2)
            z[2::3]+=13.79*held[0].goal+.4
            self.assertTrue((abs(z)<=np.tile([.25,.4,34.],2)+1.e-9).all())

    def test_results(self):
        check()
        names=set()
        for split in SETS:
            block=read(split)
            self.assertEqual(block['lock'],read('lock'))
            if split in COUNTS:self.assertEqual(len(block['rows']),COUNTS[split])
            for r in block['rows']:
                name=r['scene']['name']
                if split in COUNTS:
                    self.assertTrue(name.startswith('forge_'+split))
                    self.assertNotIn(name,names)
                    names.add(name)
                    self.assertEqual(set(r['runs']),set(ARMS))
                for a in r['runs'].values():
                    if a['fast']:
                        self.assertEqual(a['state'],'finish')
                        self.assertFalse(a['contacts'])
                        self.assertLess(abs(a['end']['y']),.29)
                        self.assertTrue(all(v['air']>100 and v['gap']>0 and v['over'] and v['speed']>=1.8
                            and v['airAtCentre'] for v in a['rails']))
            if split.endswith(('brake','pair_stop')):
                for arm,stats in block['stats'].items():
                    self.assertEqual(stats['strictStop'],sum(stopped(r,arm,split.endswith('pair_stop')) for r in block['rows']))
