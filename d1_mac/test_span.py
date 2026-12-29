"""Verify the sealed comparisons independently of the metric renderer."""
import unittest
from collections import Counter
from copy import deepcopy
import numpy as np
from .span_course import SEEDS,COUNTS,courses
from .span_data import collect,read,ROOT
from .span_eval import ARMS,PRIMARY,SETS,actor,beat,check,describe,previous
from .span_fit import labels,array,SEEDS as MODELS
from .span_stop import stopped
from .span_value import policy,estimate,unpack


class SpanTest(unittest.TestCase):
    def test_masks(self):
        r=dict(state='collision',contacts=[[0,'FL_foot']],fast=False,gaps=[[.4]*4]*2,
               speeds=[None,None],actions=0,brake=None,peak=.12)
        y=labels(r,'air')
        self.assertTrue(np.isnan([y[5],y[6],y[8]]).all())
        self.assertEqual([y[i] for i in (2,4,9,10)],[1.,1.,0.,0.])
        r.update(contacts=[[1,'RL_calf']],actions=2,speeds=[2.,None])
        self.assertEqual(labels(r,'air')[8:], [.2,1.,1.])
        self.assertEqual(labels(r,'next')[8:], [0.,1.,1.])
        self.assertEqual(labels(r,'next')[5],1.)
        self.assertTrue(np.isnan(labels(r,'next')[6]))

    def test_streams(self):
        check()
        self.assertEqual(len(set(SEEDS.values())),len(SEEDS))
        keys=set()
        for name,n in COUNTS.items():
            rows=list(courses(name))
            self.assertEqual(len(rows),n)
            for row in rows:
                self.assertNotIn(row['noise'],keys)
                keys.add(row['noise'])
            if name in SETS:
                self.assertEqual(rows,[r['scene'] for r in read(name)['rows']])
            if name in ('train','cal','probe'):
                data=read(name)
                self.assertEqual([r['name'] for r in data],[r['name'] for r in rows])
                x,y=array(name)
                self.assertEqual(x.shape,(len(y),87))
                self.assertEqual(y.shape[1:],(7,587))
                self.assertTrue(np.isfinite(x).all())
                valid=np.isfinite(y[:,:,11:].reshape(-1,24,24))
                self.assertTrue((valid==valid[:,:,:1]).all())
                self.assertFalse((valid[:,1:]&~valid[:,:-1]).any())

    def test_matched_branch(self):
        rows=read('train')
        paths=np.load(ROOT/'train.npz')['paths']
        i,row=next((i,r) for i,r in enumerate(courses('train'))
                   if 'runs' in rows[i] and rows[i]['anchor']=='air')
        data,result=collect((i,row))
        self.assertEqual(data,rows[i])
        np.testing.assert_array_equal(result,paths[i])
        self.assertEqual(len(data['runs']),7)

    def test_selection(self):
        self.assertEqual(len(read('route')),12)
        self.assertEqual(tuple(m['seed'] for m in actor('span')['models']),MODELS)
        for mode,result in read('selection').items():
            chosen=result['candidates'][result['best']]
            self.assertEqual(chosen['key'],max(c['key'] for c in result['candidates']))
            self.assertEqual(len(chosen['trials']),COUNTS['dev'])
            for k,v in chosen['net'].items():
                self.assertEqual(actor(mode)[k],v)
        self.assertNotEqual(actor('initial')['weights'],actor('span')['weights'])

    def test_scores(self):
        net=actor('span')
        models=unpack(net)
        x,_=array('probe')
        for row in x:
            y,paths=estimate(models,row)
            self.assertEqual(paths.shape,(7,24,24))
            self.assertTrue(np.isfinite(paths).all() and np.isfinite(y).all())
            self.assertGreater(np.ptp(paths[:,0,6]),0.)
            plan=policy(net,models,row,'span')
            self.assertEqual(plan['path'],paths[plan['index']].round(7).tolist())
            self.assertNotEqual(policy(net,models,row,'no_stop')['index'],6)
            for col,value in ((26,1.),(19,.15)):
                z=row.copy()
                z[col]=value
                self.assertNotEqual(policy(net,models,z,'span')['index'],6)

    def test_acceptance(self):
        check()
        for key in SETS:
            data=read(key)
            self.assertEqual(data['lock'],read('lock'))
            for row in data['rows']:
                for arm,r in row['runs'].items():
                    # An obstacle never reached has no centre sample. Missing
                    # measurements must fail, even if there was a long flight.
                    for rail in r['rails']:
                        if 'airAtCentre' not in rail:
                            self.assertIsNone(rail['speed'])
                            self.assertFalse(r['fast'])
                    good=all(l['speed'] is not None and l['speed']>=1.8 and l['air']>100
                             and l['airAtCentre'] and l['gap']>0. and l['over'] for l in r['rails'])
                    self.assertEqual(r['fast'],r['state']=='finish' and good)
                    if r['fast']:
                        self.assertFalse(r['contacts'] or r['brake'])
                        self.assertLess(abs(r['end']['y']),.29)
                        self.assertEqual(len(r['rails']),len(row['scene']['sequence']))
                    if arm=='span':
                        for p in r['plans']:
                            self.assertEqual(np.shape(p['pred']),(7,15))
                            self.assertGreaterEqual(p['pred'][p['index']][-1],
                                max(a[-1] for a in p['pred'])-1e-7)
            if data['rows'][0]['holds']:
                for m,stats in data['stats'].items():
                    successes=[r for r in data['rows'] if stopped(r,m,key=='pair_stop')]
                    self.assertEqual(len(successes),stats['strictStop'])
                    for r in successes:
                        s=r['runs'][m];hold=r['holds'][m]
                        self.assertFalse(s['contacts'])
                        self.assertGreaterEqual(s['brake']['rest'],.4)
                        self.assertEqual(s['brake']['duration'],2.)
                        self.assertEqual(hold['seconds'],6.)
                        self.assertGreater(hold['minGap'],0.)
                        failed=deepcopy(r)
                        failed['holds'][m]['held']=False
                        self.assertFalse(stopped(failed,m,key=='pair_stop'))

    def test_statistics(self):
        rows=read('test')['rows']+read('stress')['rows']
        self.assertEqual(sum(map(beat,rows)),64)
        self.assertEqual(len(rows),224)
        self.assertEqual(set(Counter(r['scene']['group'] for r in rows).values()),{56})
        stats=read('summary')['all']
        self.assertEqual(set(stats),set(ARMS))
        self.assertEqual(len(PRIMARY),12)
        for key,s in describe(rows).items():
            for metric,value in s.items():self.assertEqual(value,stats[key][metric])
        self.assertTrue(all(stats[a]['p']<=stats[a]['holm']<=1. for a in PRIMARY))
        self.assertEqual(len(read('review')['problems']),23)

    def test_prism_archive(self):
        prior=[r for key in ('test','stress') for r in previous.read(key)['rows']]
        for row,old in zip(read('archive')['rows'],prior,strict=True):
            r=row['runs']['prism'].copy()
            self.assertFalse(r.pop('plans'))
            self.assertEqual(r,old['runs']['prism'])
            self.assertEqual(row['scene'],old['scene'])
        self.assertEqual(len(read('regression')['rows']),636)
