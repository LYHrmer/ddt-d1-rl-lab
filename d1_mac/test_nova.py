"""Checks independent of performance thresholds and JavaScript porting tests."""
import unittest
import numpy as np
from .nova_eval import check,read,actor,ARMS,SETS
from .nova_policy import SIZE,Nova
from .nova_course import SEEDS,COUNTS,courses
from .nova_trial import run
from .flux_trial import demo
from .span_stop import stopped

class NovaAudit(unittest.TestCase):
    def test_seal(self):
        check()
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        self.assertEqual(len(ARMS),15)
        self.assertEqual(len(actor('nova')['theta']),SIZE)
        self.assertFalse({'actions','heads','blend','smooth','option'}&set(actor('nova')))
        history=read('training')
        self.assertEqual(sum(len(t['trials']) for t in history),1568)
        for epoch in history:
            rows=epoch['trials']
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a['name'],b['name'])
                self.assertTrue(a['name'].startswith(('nova_train','nova_stop_train')))
        for d in read('dev').values():
            self.assertEqual(len(d['runs']),96)
            for r in d['runs']:self.assertTrue(r['name'].startswith(('nova_dev','nova_stop_dev')))
        self.assertEqual(read('final')['theta'],history[read('selection')['epoch']-1]['theta'])

    def test_no_template(self):
        from unittest.mock import patch
        from .flux_policy import Flux
        from .kite_policy import Kite
        from .apex_policy import Apex
        from .keel_policy import Keel
        def forbidden(*args):raise AssertionError('template, old trigger or Apex choice')
        with patch.object(Flux,'advance_phase',forbidden),patch.object(Kite,'horizon',forbidden), \
             patch.object(Keel,'observe',forbidden),patch.object(Apex,'decide',forbidden):
            r=run(demo(),actor('nova'))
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
        result=run(demo(),actor('nova'),trace=capture)
        self.assertEqual(result['agency']['packets'],len(taps))
        self.assertEqual(len(result['actions']),3)
        self.assertTrue(result['fast'])
        for event in result['actions']:
            i=round(event['t']*50)
            self.assertGreater(taps[i][2],0.)
            self.assertGreater(taps[i+event['duration']][2],0.)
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
                    self.assertTrue(name.startswith('nova_'+split))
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
