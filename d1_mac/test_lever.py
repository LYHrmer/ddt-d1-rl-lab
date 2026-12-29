"""End-to-end contract checks for the sealed Lever experiment."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np
from .lever_course import SEEDS,COUNTS,courses
from .lever_data import collect,read
from .lever_eval import ARMS,PRIMARY,SETS,actor,beat,check,describe,previous
from .lever_fit import labels,array,SEEDS as NETWORKS
from .lever_value import choose,estimate,unpack
from .span_stop import stopped


class LeverTest(unittest.TestCase):
    def test_streams(self):
        from .span_course import SEEDS as OLD
        check()
        self.assertFalse(set(SEEDS.values())&set(OLD.values()))
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        seen=set()
        for split,n in COUNTS.items():
            rows=list(courses(split))
            self.assertEqual(len(rows),n)
            for row in rows:
                self.assertNotIn(row['noise'],seen)
                seen.add(row['noise'])
            if split in SETS:
                self.assertEqual(rows,[r['scene'] for r in read(split)['rows']])
            if split in ('train','cal','probe','halt'):
                self.assertEqual([r['name'] for r in rows],[r['name'] for r in read(split)])
                x,y=array(split)
                self.assertTrue(np.isfinite(x).all())
                self.assertEqual(x.shape,(len(y),20 if split=='halt' else 72))
                self.assertEqual(y.shape[1:],(3,3) if split=='halt' else (7,17))

    def test_prior_sweep(self):
        a=read('pilot')['rows'];b=read('timing')['rows']
        self.assertEqual(len(a),40)
        self.assertEqual([(r['name'],r['runs'][0]) for r in a],[(r['name'],r['runs'][0]) for r in b])
        self.assertEqual(sum(r['rear'] for r in read('before')),25)

    def test_identical_prefix(self):
        for split in ('train','halt'):
            rows=read(split)
            i,s=next((i,r) for i,r in enumerate(courses(split)) if 'runs' in rows[i])
            self.assertEqual(collect((i,s,split)),rows[i])

    def test_termination_masks(self):
        r=dict(state='collision',actions=[[1.,2.]],contacts=[[0,'RR_calf']],feedback=[],fast=False,
               gaps=[[.04,.02,.01,.005],[.40]*4],energy=355.)
        y=labels(r,59)
        self.assertEqual((y[2],y[9],y[6],y[4]),(0.,1.,1.,0.))
        self.assertTrue(np.isnan(y[[0,1,3,7,8,13,14,15]]).all())
        r.update(contacts=[[1,'FL_foot']],feedback=[[0.]*13]*8)
        r['actions'].append([3.,2.1])
        y=labels(r,59)
        self.assertEqual((y[0],y[1],y[2],y[4],y[14]),(.04,.02,.005,1.,2.1))
        self.assertAlmostEqual(y[13],1.84)
        self.assertTrue(np.isnan(y[[7,15]]).all())
        self.assertEqual(y[8],0.)

    def test_selection(self):
        self.assertEqual(len(read('route')),12)
        for key in ('lever','direct'):
            for l in ('models','brakes'):
                models=actor(key)[l]
                self.assertEqual(tuple(m['seed'] for m in models),NETWORKS)
                self.assertTrue(all(np.isfinite(m['loss']).all() for m in models))
        for name,s in read('selection').items():
            best=s['candidates'][s['best']]
            self.assertEqual(best['key'],max(v['key'] for v in s['candidates']))
            self.assertEqual(len(best['trials']),64)
            for k,v in best['net'].items():self.assertEqual(actor(name)[k],v)

    def test_effects(self):
        net=actor('lever')
        models=unpack(net)
        x,_=array('probe')
        for z,row in zip(x,read('choices'),strict=True):
            raw=estimate(models[0],z)
            self.assertEqual(raw.shape,(7,17))
            self.assertEqual(raw[0,7],0.)
            p=choose(models,net,z,'load')
            self.assertEqual(p['index'],row['index'])
            self.assertEqual(p['pred'],row['pred'])
            scores=np.array(p['pred'])
            self.assertTrue((scores[:,11:13]<=scores[:,1:3]).all())
            self.assertTrue(np.isfinite(scores).all())
            self.assertEqual(scores[p['index'],10],scores[:,10].max())
        x,_=array('halt')
        for z in x:
            self.assertNotEqual(choose(models,net,z,'brake','no_stop')['index'],2)

    def test_gates(self):
        check()
        for split in SETS:
            study=read(split)
            self.assertEqual(study['lock'],read('lock'))
            for row in study['rows']:
                for mode,r in row['runs'].items():
                    passed=all(l['speed'] is not None and l['speed']>=1.8 and l['air']>100
                        and l['airAtCentre'] and l['over'] and l['gap']>0 for l in r['rails'])
                    self.assertEqual(r['fast'],r['state']=='finish' and passed)
                    if r['fast']:
                        self.assertFalse(r['contacts'] or r['brake'])
                        self.assertLess(abs(r['end']['y']),.29)
                        self.assertEqual(len(r['rails']),len(row['scene']['sequence']))
                    if mode=='no_stop':self.assertNotEqual(r['reason'],'forecast')
                    if mode=='lever':
                        for e in r['effects']:
                            shape=(7,17) if e['stage']=='load' else (3,4)
                            self.assertEqual(np.shape(e['pred']),shape)
                            if e['stage']=='brake':
                                self.assertEqual(e['option']==6,e['index']==2)
            if study['rows'][0]['holds']:
                pair=split.endswith('pair_stop')
                for mode,v in study['stats'].items():
                    good=[r for r in study['rows'] if stopped(r,mode,pair)]
                    self.assertEqual(v['strictStop'],len(good))
                    for row in good:
                        b=row['runs'][mode]['brake']
                        self.assertGreaterEqual(b['rest'],.4)
                        self.assertEqual(b['duration'],2.)
                        self.assertGreater(row['holds'][mode]['minGap'],0.)
                        self.assertEqual(row['holds'][mode]['seconds'],6.)
                        failed=deepcopy(row)
                        failed['holds'][mode]['held']=False
                        self.assertFalse(stopped(failed,mode,pair))

    def test_pairs(self):
        rows=read('test')['rows']+read('stress')['rows']
        self.assertEqual(len(rows),224)
        self.assertEqual(sum(map(beat,rows)),64)
        self.assertEqual(set(Counter(r['scene']['group'] for r in rows).values()),{56})
        self.assertEqual(len(PRIMARY),16)
        s=read('summary')['all']
        self.assertEqual(set(s),set(ARMS))
        for mode,r in describe(rows).items():
            for k,v in r.items():self.assertEqual(s[mode][k],v)
        self.assertTrue(all(s[m]['p']<=s[m]['holm']<=1. for m in PRIMARY))

    def test_archive(self):
        rows=read('archive')['rows']
        old=[r for split in ('test','stress') for r in previous.read(split)['rows']]
        for r,v in zip(rows,old,strict=True):
            self.assertEqual(r['scene'],v['scene'])
            self.assertEqual(r['runs']['span'],v['runs']['span'])
        self.assertEqual(len(read('review')['problems']),46)
        self.assertEqual(len(read('regression')['rows']),860)

    def test_brake_observation_mask(self):
        # The tree and the three-way value head see the same optical evidence.
        m=actor('lever')
        brain=unpack(m)
        rng=np.random.default_rng(294713)
        for net in m['brakes']:
            w=np.array(net['layers'][0][0])
            self.assertTrue((np.delete(w,15,axis=1)==0.).all())
        tree=actor('rule')['brake']
        self.assertEqual(tree['feature'],15)
        for count in range(5):
            x=np.zeros(20)
            x[15]=count
            ref=choose(brain,m,x,'brake')
            for _ in range(5):
                z=rng.normal(size=20)
                z[15]=count
                self.assertEqual(ref,choose(brain,m,z,'brake'))

    def test_audits(self):
        modes=read('changes')
        r=read('review')
        rows=read('probe_audit')
        self.assertEqual(len(rows),r['probe']['n'])
        for v,c in zip(rows,read('choices'),strict=True):
            self.assertEqual(v['action'],c['index'])
            self.assertEqual(v['name'],c['name'])
            self.assertEqual(v['fast'],v['allFast'][c['index']])
            self.assertEqual(v['base'],v['allFast'][0])
            self.assertAlmostEqual(sum(v['contribution'].values()),v['scoreDelta'],delta=2.e-5)
        report=r['groups']['all']['arms']['lever']
        self.assertEqual(len(modes['untriggered']),report['missed'])
        self.assertEqual(len(modes['stops']),report['outcomes']['veto'])
        self.assertEqual(len(set(c['name'] for c in modes['stops'])),len(modes['stops']))
        self.assertEqual(len(read('diagnostics')['calf']),6)
        for key in ('archive','all'):
            for g in r['groups'][key]['warnings'].values():
                for k in ('lower','mean','risk','prior'):
                    self.assertEqual(g[k]['tp']+g[k]['fn'],g['low'])
                    self.assertLessEqual(g[k]['fp'],g['n']-g['low'])
                    self.assertLessEqual(g[k]['contactMiss'],g['hits'])
