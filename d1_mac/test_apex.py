"""Guard the protocol, actual activation paths, and sealed endpoints."""
import hashlib
import unittest
from unittest.mock import patch
import numpy as np
from .apex_course import courses,COUNTS,SEEDS
from .apex_eval import check,actor,read,ARMS,SETS,describe,previous,simulate
from .apex_collect import ACTIONS
from .span_stop import stopped
from .flux_policy import Flux
from .prism_policy import Prism
from .kite_policy import step
from .apex_data import ROOT

class ApexAudit(unittest.TestCase):
    def test_seal(self):
        check()
        self.assertEqual(read('training')['trials'],2688)
        self.assertEqual(actor('apex')['base'],previous.read('actor'))
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        self.assertEqual(len(ARMS),14)
        self.assertEqual(read('averages')['scenes'],176)
        self.assertEqual(len(read('averages')['means']),24)

    def test_no_template(self):
        def forbidden(*a):raise AssertionError('Legacy controller in student path')
        with patch.object(Flux,'advance_phase',forbidden),patch.object(Prism,'update',forbidden):
            out=simulate(next(courses('train')),'apex')
            self.assertGreater(out['steps'],0)

    def test_memory(self):
        weights=list(map(np.asarray,actor('apex')['base']['body']))
        x=np.zeros(22);h=np.zeros(64)
        a,_,u=step(weights,x,h)
        b,_,v=step(weights,x,a)
        self.assertTrue(np.isfinite([*a,*b,*u,*v]).all())
        self.assertGreater(float(np.max(abs(u-v))),1.e-4)

    def test_split(self):
        seen=set()
        for key in SEEDS:
            rows=list(courses(key))
            self.assertEqual(len(rows),COUNTS[key])
            for s in rows:
                token=(s['sequence'][0]['x'],s['speed'],s['noise'])
                self.assertNotIn(token,seen)
                seen.add(token)
            if key in SETS:self.assertEqual(rows,[r['scene'] for r in read(key)['rows']])
        for j,row in enumerate(read('branches')):
            self.assertEqual(row['name'],'apex_train'+str(j))
            for k,r in enumerate(row['runs']):
                self.assertEqual(r['k'],k)
                if row['state'] is not None:
                    self.assertEqual(r['decision'][::2],row['state'])
                    self.assertEqual(r['decision'][1],ACTIONS[k])
                else:self.assertIsNone(r['decision'])
        for rows in read('dev').values():
            self.assertEqual(len(rows),120)
            self.assertTrue(all(r['name'].startswith(('apex_dev','apex_stop_dev','apex_validate')) for r in rows))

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
            self.assertEqual(a['runs']['kite'],b['runs']['kite'])
        self.assertEqual(read('history'),previous.read('history'))
        self.assertEqual(sum(r[1]=='finish' for r in read('history')),72)
        self.assertEqual(read('regression-platform'),previous.read('regression-platform'))

    def test_replay(self):
        data=read('replay')
        self.assertEqual(data['mounts'],22)
        self.assertEqual(data['meshes'],36)
        self.assertTrue(any(r['ref']=='kite' for r in data['pairs']))
        self.assertTrue(any(not r['tracks'][1]['ok'] for r in data['pairs']))

    def test_interventions(self):
        physical=0
        for split in ('test','stress'):
            for row in read(split)['rows']:
                runs=row['runs']
                for mode in ('no_launch','no_rear','no_drive','fixed','option_mean'):
                    if mode=='fixed' and actor('apex')['smooth']!=actor('apex')['fixedSmooth']:
                        self.assertTrue(all(e[1]==actor('apex')['fixed'] for e in runs[mode]['decisions']))
                        continue
                    if runs['apex']['decisions']:
                        a=runs['apex']['decisions'][0]
                        b=runs[mode]['decisions'][0]
                        self.assertEqual(a[::2],b[::2])
                        for i,v in enumerate(b[1]):
                            if mode in ('fixed','option_mean'):continue
                            disabled=i in {'no_launch':[0],'no_rear':[1,2],'no_drive':[3]}[mode]
                            self.assertEqual(v,0. if disabled else a[1][i])
                pair=[row['audit'][m]['flight'] for m in ('apex','no_launch')]
                if all(f and f[0] for f in pair):
                    physical+=pair[0][0][0]!=pair[1][0][0]
        self.assertGreater(physical,0)

    def test_servos(self):
        for key in ('test','stress'):
            for r in read(key)['rows']:
                audit=r['audit']['apex']['servo']
                self.assertLessEqual(audit['materialTicks'],audit['active'])
                self.assertIn(r['runs']['apex']['steps']-audit['active'],(0,1))
                issued,saturated,first,any_pulse,one,five=np.asarray(audit['counts'])
                self.assertTrue(np.all((five<=one)&(one<=any_pulse)&(first<=any_pulse)&(any_pulse<=issued)))
                self.assertTrue(np.all(saturated<=5*audit['active']))
