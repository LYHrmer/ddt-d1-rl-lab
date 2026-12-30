"""Checks independent of performance thresholds and JavaScript porting tests."""
import unittest
import numpy as np
from .echo_eval import check,read,actor,ARMS,SETS
from .echo_policy import Echo
from .echo_course import SEEDS,COUNTS,courses
from .echo_eval import simulate
from .flux_trial import demo
from .span_stop import stopped

class EchoAudit(unittest.TestCase):
    def test_seal(self):
        check()
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        self.assertEqual(len(ARMS),16)
        from .echo_dev import model
        self.assertEqual(actor('echo'),model('full',*read('selection')['choice']))
        self.assertFalse({'actions','heads','blend','smooth','option'}&set(actor('echo')))
        for key,n in [('identify',320),('train',384),('roll',288),('validate',56)]:
            rows=read('collect_'+key)
            self.assertEqual(len(rows),n*2)
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a['name'],b['name'])
                self.assertEqual([a['sign'],b['sign']],[1,-1])
                self.assertTrue(a['name'].startswith(('echo_'+key,) if key!='roll' else ('echo_probe','echo_route')))
        for rows in read('dev').values():
            self.assertEqual(len(rows),160)
            for r in rows:self.assertTrue(r['name'].startswith(('echo_dev','echo_inspect','echo_stop_dev')))
        for arm in ('full','local','unmodeled'):
            t=read('training_'+arm)
            self.assertEqual(t['keys'],['identify','train','roll'])
            self.assertEqual(len(t['history']),34)
            self.assertGreater(t['history'][-1]['recurrentChange'],0.)
        for k in ('world','rail2'):
            self.assertGreater(read('training_full')['final'][k]['core'],0.)
        self.assertGreater(read('training_full')['final']['firstMotor'],0.)
        self.assertEqual(read('training_unmodeled')['history'][-1]['loss'][1],0.)

    def test_carry_gradient(self):
        import torch
        from .echo_train import Actor,segment_forward
        torch.manual_seed(123)
        m=Actor()
        z=torch.zeros((2,8,81),requires_grad=True)
        with torch.no_grad():z[0,3,22]=1.
        a,_=m(z[:,:,:44])
        b,_=segment_forward(m,z)
        torch.testing.assert_close(a,b)
        grad=lambda output:torch.autograd.grad(output[0,-1].sum(),z)[0][0,:4].norm().item()
        self.assertGreater(grad(a),0.)
        self.assertEqual(grad(b),0.)

    def test_no_template(self):
        from unittest.mock import patch
        from .flux_policy import Flux
        from .kite_policy import Kite
        from .apex_policy import Apex
        from .keel_policy import Keel
        def forbidden(*args):raise AssertionError('template, old trigger or Apex choice')
        with patch.object(Flux,'advance_phase',forbidden),patch.object(Kite,'horizon',forbidden), \
             patch.object(Keel,'observe',forbidden),patch.object(Apex,'decide',forbidden):
            r=simulate(demo(),'echo')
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
            else:taps.append((a.tick,a.start,np.linalg.norm(a.core)))
        result=simulate(demo(),'echo',trace=capture)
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
                    self.assertTrue(name.startswith('echo_'+split))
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
