"""Regressions for the frozen native policy and independent evaluation."""
from collections import Counter
import unittest
import numpy as np
from .prism_course import SEEDS,COUNTS,courses
from .prism_data import read
from .prism_eval import check,describe,ARMS,PRIMARY,SETS,actor,beat,simulate
from .prism_policy import OPTIONS
from .prism_fit import target,SEEDS as NETWORKS
from .prism_value import predict,unpack,rank
from .prism_trial import run


class PrismTest(unittest.TestCase):
    def test_censoring(self):
        g=target(dict(state='collision',hits=[[0,'RL_calf']],fast=False,gaps=[.04,.05,.06,.0006]))
        self.assertTrue(np.isnan(g[0:3]).all() and np.isnan(g[4:9]).all())
        self.assertEqual((g[3],g[9],g[10]),(0.,1.,1.))

    def test_matching(self):
        row=next(courses('pilot'))
        base=simulate(row,'vault')
        x=None
        for i in range(len(OPTIONS)):
            r=run(row,i,'fixed')
            e=r['actions'][0]
            pair=[e.pop(key)['x'] for key in ('early','decision')]
            if not i:
                self.assertEqual(base,r)
                x=pair
            self.assertEqual(x,pair)

    def test_streams(self):
        check()
        self.assertEqual(len(SEEDS),len(set(SEEDS.values())))
        seen=set()
        for key,n in COUNTS.items():
            rows=list(courses(key))
            self.assertEqual(len(rows),n)
            for row in rows:
                self.assertNotIn(row['noise'],seen)
                seen.add(row['noise'])
            if key in ('test','stress','brake'):
                self.assertEqual(rows,[r['scene'] for r in read(key)['rows']])

    def test_fit(self):
        self.assertEqual(len(read('route')),12)
        self.assertEqual(len(read('train')),512)
        for name in ('prism','no_edges'):
            net=actor(name)
            self.assertEqual(tuple(m['seed'] for m in net['ensemble']),NETWORKS)
            self.assertTrue(all(np.isfinite(m['history']).all() for m in net['ensemble']))
        old=actor('no_edges')
        for m in old['ensemble']:self.assertFalse(np.any(np.array(m['layers'][0][0])[:,29:]))
        for k,opt in read('selection').items():
            chosen=opt['candidates'][opt['best']]
            self.assertEqual(chosen['key'],max(c['key'] for c in opt['candidates']))
            self.assertEqual(len(chosen['trials']),64)
            for name,value in chosen['net'].items():self.assertEqual(actor(k)[name],value)

    def test_table(self):
        net=actor('prism')
        model=unpack(net)
        used=set()
        for row in read('probe'):
            if 'runs' not in row:continue
            y=predict(model,row['x'][1])
            self.assertEqual(y.shape,(len(OPTIONS),15))
            self.assertTrue(np.all(y[:,11:]<=y[:,:4]))
            self.assertTrue(np.ptp(y[:,0])>.0)
            used.add(int(rank(y,net['weights'],'prism')[:,11].argmax()))
        self.assertGreater(len(used),1)

    def test_acceptance(self):
        check()
        lock=read('lock')
        for key in SETS:
            data=read(key)
            self.assertEqual(data['lock'],lock)
            for r in data['rows']:
                for a in r['runs'].values():
                    if not a['fast']:continue
                    self.assertFalse(a['contacts'] or a['brake'])
                    self.assertEqual(a['state'],'finish')
                    self.assertLess(abs(a['end']['y']),.29)
                    for l in a['rails']:
                        self.assertTrue(l['air']>100 and l['airAtCentre'] and l['gap']>0 and
                                        l['over'] and l['speed']>=1.8)
        rows=read('test')['rows']+read('stress')['rows']
        self.assertEqual(sum(map(beat,rows)),64)
        self.assertEqual(len(rows),224)
        self.assertEqual(set(Counter(r['scene']['group'] for r in rows).values()),{56})
        stats=read('summary')['all']
        self.assertEqual(set(stats),set(ARMS))
        for key,s in describe(rows).items():
            for metric,value in s.items():self.assertEqual(value,stats[key][metric])
        self.assertTrue(all(stats[a]['p']<=stats[a]['holm']<=1. for a in PRIMARY))

    def test_reference(self):
        old=read('review')['historical']
        for k in ('0','8'):self.assertEqual(old[k]['low'],30)
        self.assertEqual(old['0']['old']['fn'],30)
        self.assertEqual(old['8']['old']['fn'],27)

    def test_held_reference_and_legacy_data(self):
        from .prism_eval import previous
        source=[r for split in ('old_brake','brake') for r in previous.read(split)['rows']]
        archive=read('old_brake')
        self.assertEqual(archive['mismatchedAtTwoSeconds'],['keel_brake22'])
        self.assertEqual(len(archive['rows']),128)
        for old,r in zip(source,archive['rows'],strict=True):
            self.assertEqual(old['scene'],r['scene'])
            self.assertEqual(old['hold'],r['vaultHold'])
            full=r['runs']['vault'].copy()
            for k,(before,after) in r['sixSecondDiff'].items():
                self.assertEqual(full[k],before)
                full[k]=after
            full.pop('bodyMin')
            self.assertEqual(old['runs']['vault'],full)
            self.assertTrue(r['hold']['held'] and r['hold']['seconds']==6.)
        for r in read('brake')['rows']:
            self.assertTrue(r['hold']['held'] and r['hold']['seconds']==6.)
        self.assertEqual(sum('motions' not in r['scene'] for r in read('regression')['rows']),90)
