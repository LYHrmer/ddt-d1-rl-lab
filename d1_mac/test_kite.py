"""Guard the protocol, actual activation paths, and sealed endpoints."""
import hashlib
import unittest
from unittest.mock import patch
import numpy as np
from .kite_course import courses,COUNTS,SEEDS
from .kite_eval import check,actor,read,ARMS,SETS,describe,previous,simulate
from .kite_audit import verify
from .span_stop import stopped
from .flux_policy import Flux
from .prism_policy import Prism
from .kite_policy import step
from .kite_data import ROOT

class KiteAudit(unittest.TestCase):
    def test_seal(self):
        check()
        self.assertEqual(verify(read('training')),read('gradient_check'))
        self.assertEqual(len(read('refine')),36)
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        self.assertEqual(len(ARMS),14)
        self.assertEqual(read('averages')['scenes'],176)
        self.assertEqual(len(read('averages')['means']),24)

    def test_no_template(self):
        def forbidden(*a):raise AssertionError('Legacy controller in student path')
        with patch.object(Flux,'advance_phase',forbidden),patch.object(Prism,'update',forbidden):
            out=simulate(next(courses('train')),'kite')
            self.assertGreater(out['steps'],0)

    def test_memory(self):
        weights=list(map(np.asarray,actor('kite')['body']))
        x=np.zeros(22);h=np.zeros(64)
        a,_,u=step(weights,x,h)
        b,_,v=step(weights,x,a)
        self.assertTrue(np.isfinite([*a,*b,*u,*v]).all())
        self.assertGreater(float(np.max(abs(u-v))),1.e-4)

    def test_split(self):
        seen=set()
        for key in ('train','route','stop_train','dev','stop_dev','test','stress','brake','pair_stop'):
            rows=list(courses(key))
            self.assertEqual(len(rows),COUNTS[key])
            for s in rows:
                token=(s['sequence'][0]['x'],s['speed'],s['noise'])
                self.assertNotIn(token,seen)
                seen.add(token)
            if key in SETS:self.assertEqual(rows,[r['scene'] for r in read(key)['rows']])
        for stage in ('training','refine'):
            for epoch in read(stage):
                for record in epoch['trials']:
                    self.assertTrue(record['name'].startswith(('kite_train','kite_stop_train','kite_route')))

    def test_scores(self):
        summary=read('summary')
        rows=[]
        for key in SETS:
            task=read(key)
            self.assertEqual(task['lock'],read('lock'))
            if key in ('test','stress','brake','pair_stop'):
                for row in task['rows']:self.assertEqual(list(row['runs']),list(ARMS))
            if key in ('test','stress'):rows+=task['rows']
            for mode,stats in task['stats'].items():
                if key.endswith(('brake','pair_stop')):
                    ok=sum(stopped(row,mode,key.endswith('pair_stop')) for row in task['rows'])
                    self.assertEqual(ok,stats['strictStop'])
                else:
                    runs=[r['runs'][mode] for r in task['rows']]
                    for r in runs:
                        fast=r['state']=='finish' and abs(r['end']['y'])<.29 and not r['contacts'] and all(
                            l['speed'] is not None and l['speed']>=1.8 and l['air']>100 and l['over'] and
                            l['airAtCentre'] and l['gap']>0. for l in r['rails'])
                        self.assertEqual(r['fast'],fast)
                    self.assertEqual(stats['success'],sum(r['fast'] for r in runs))
        self.assertEqual(len(rows),224)
        stats=describe(rows)
        value=0.
        for i,name in enumerate(sorted(ARMS[1:],key=lambda k:stats[k]['p'])):
            value=max(value,min(1.,(len(ARMS)-1-i)*stats[name]['p']))
            self.assertEqual(dict(stats[name],holm=value),summary['all'][name])

    def test_archive(self):
        past=[r for key in ('test','stress') for r in previous.read(key)['rows']]
        for a,b in zip(past,read('archive')['rows'],strict=True):
            self.assertEqual(a['scene'],b['scene'])
            self.assertEqual(a['runs']['vista'],b['runs']['vista'])
        self.assertEqual(read('history'),previous.read('history'))
        self.assertEqual(sum(r[1]=='finish' for r in read('history')),72)
        self.assertEqual(read('regression-platform'),previous.read('regression-platform'))

    def test_replay(self):
        data=read('replay')
        self.assertEqual(data['mounts'],22)
        self.assertEqual(data['meshes'],36)
        self.assertTrue(any(r['ref']=='vista' for r in data['pairs']))
        self.assertTrue(any(not r['tracks'][1]['ok'] for r in data['pairs']))

    def test_interrupted_ablation(self):
        original=read('lock_initial')
        fix=read('tied_fix')
        self.assertEqual(original,fix['initial'])
        self.assertEqual(fix['completedSets'],[])
        path=ROOT.parent.parent/'kite_policy.py'
        code=path.read_text()
        self.assertEqual(code.count(fix['after']),1)
        prior=code.replace(fix['after'],fix['before'])
        self.assertEqual(hashlib.sha256(prior.encode()).hexdigest(),original['sha']['kite_policy.py'])
        expected=read('lock')
        expected['sha']['kite_policy.py']=original['sha']['kite_policy.py']
        self.assertEqual(original,expected)

    def test_counterfactual(self):
        timing=read('timing')
        self.assertTrue(timing['postHoc'])
        self.assertEqual(timing['lock'],read('lock'))
        self.assertEqual(len(timing['rows']),224)
        for r in timing['rows']:
            a,b=r['runs']['kite'],r['runs']['zero_lead']
            self.assertTrue(all(e['lead']==0 for e in b['actions']))
            if not any(e['lead'] for e in a['actions']):
                self.assertEqual(a,dict(b,proposals=a['proposals']))
                self.assertEqual(r['audit']['kite'],r['audit']['zero_lead'])

    def test_servos(self):
        for key in ('test','stress'):
            for r in read(key)['rows']:
                audit=r['audit']['kite']['servo']
                self.assertLessEqual(audit['materialTicks'],audit['active'])
                self.assertIn(r['runs']['kite']['steps']-audit['active'],(0,1))
                issued,saturated,first,any_pulse,one,five=np.asarray(audit['counts'])
                self.assertTrue(np.all((five<=one)&(one<=any_pulse)&(first<=any_pulse)&(any_pulse<=issued)))
                self.assertTrue(np.all(saturated<=5*audit['active']))
