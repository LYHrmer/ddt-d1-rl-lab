"""Reproducibility, causal sensor intervention, acceptance and paired-score tests."""
import unittest
import numpy as np
from collections import Counter
from .vault_eval import (ARMS,SETS,read,digest,describe,accuracy,PRIMARY,same,previous,simulate)
from .vault_value import fit
from .vault_gap import unpack,predict
from .vault_fit import SHAPE,MODES,EPOCHS,BATCH
from .vault_balance import proposals
from .vault_course import courses,SEEDS,COUNTS
from .vault_policy import Vault,PAIRS
from .vault_trial import frozen


class VaultModel(unittest.TestCase):
    def test_distinct_streams(self):
        self.assertEqual(len(set(SEEDS.values())),len(SEEDS))
        names=set()
        for split in ('value','train','dev'):
            batch=list(courses(split))
            self.assertEqual(len(batch),COUNTS[split])
            for row in batch:
                k=tuple((r['x'],r['d'],r['h']) for r in row['sequence'])
                self.assertNotIn(k,names)
                names.add(k)
                self.assertFalse(any(s[-1]=='beat' for s in row['motions']))
        self.assertEqual([r['name'] for r in courses('value')],[r['name'] for r in read('returns')])

    def test_value_from_returns(self):
        rows=read('returns')
        model=fit(rows)
        for k,v in model.items():
            np.testing.assert_allclose(v,read('gap')[k],rtol=0,atol=1.e-10)
        for path in rows:
            for i,age,x in path['samples']:
                self.assertEqual(len(x),19)
                self.assertLessEqual(len(path['targets']),4)
                self.assertEqual(len(path['targets'][i]),2)
                self.assertGreaterEqual(age,0)
        self.assertTrue(np.isfinite(model['weights']).all())

    def test_early_velocity(self):
        p=Vault(dict(frozen(),vault=[0.]*72),2.1)
        p.tick=10
        p.track=[(7,2.6)]
        p.early=[(4,2.521),(7,2.55)]
        self.assertAlmostEqual(p.motion(0),2.629)
        p.tick=17
        p.centre=2.6
        self.assertEqual(p.motion(0),2.6)

    def test_intervene_on_clearance(self):
        # Keep all joint and optical observations constant; replace only
        # the gap estimate by its training mean, as in the no_gap arm.
        m=dict(frozen(),vault=read('actor')['w'])
        v=Vault(m,2.1)
        g=Vault(m,2.1,'no_gap')
        for p in (v,g):
            p.start=5
            p.tick=24
            p.seen=[(.11,.13)]*5
            p.track=[(1,2.)]
            p.phase=19
            p.gaps=[.07,.005]
            p.choose(.8,2.1)
        self.assertGreater(np.linalg.norm(v.u-g.u),.001)
        original=g.u.copy()
        g.gaps=[.001,.09]
        g.choose(.8,2.1)
        np.testing.assert_array_equal(g.u,original)


class VaultLocked(unittest.TestCase):
    def test_budget_and_ranking(self):
        self.assertEqual(read('lock'),digest())
        ids=None
        for arm in MODES:
            log=[g for g in read('training') if g['mode']==arm]
            self.assertEqual(len(log),EPOCHS)
            self.assertTrue(all(len(v['scores'])==BATCH*2 for v in log))
            now=sum((v['ids'] for v in log),[])
            if ids is not None:self.assertEqual(now,ids)
            ids=now
            self.assertEqual(sorted(ids),list(range(128)))
            seeds=[r for r in read('candidates') if r['mode']==arm]
            self.assertEqual(len(seeds),4)
            options=read('selection_'+arm)
            self.assertEqual(options[0],max(seeds,key=lambda v:v['quality']))
            for proposal,record in zip(proposals(options[0]),options[1:],strict=True):
                np.testing.assert_allclose(proposal['w'],record['w'],atol=1.e-10)
            self.assertTrue(all(len(v['dev'])==36 for v in options+seeds))
            best=max(options,key=lambda v:v['quality'])
            self.assertEqual(read('actor' if arm=='vault' else arm),{k:v for k,v in best.items() if k!='dev'})
            mat=np.reshape(best['w'],SHAPE)
            if arm=='rule':self.assertFalse(np.any(mat[:,2:]))
            if arm=='shared':
                for a,b in PAIRS:np.testing.assert_array_equal(mat[a],mat[b])

    def test_independence(self):
        self.assertEqual(read('lock'),digest())
        keys=set()
        for split in SEEDS:
            scenes=list(courses(split))
            if split in ('test','stress','brake'):
                self.assertEqual(scenes,[r['scene'] for r in read(split)['rows']])
            for scene in scenes:
                key=tuple((v['x'],v['h'],v['d']) for v in scene['sequence'])
                self.assertNotIn(key,keys)
                keys.add(key)
                if any(z[-1]=='beat' for z in scene['motions']):self.assertEqual(split,'stress')
        self.assertEqual(sum(any(z[-1]=='beat' for z in s['motions']) for s in courses('stress')),64)

    def test_history(self):
        archived=previous.read('test')['rows']+previous.read('stress')['rows']
        current=read('archive')['rows']
        self.assertEqual(len(current),112)
        for a,b in zip(current,archived,strict=True):
            self.assertEqual(a['scene'],b['scene'])
            self.assertTrue(same(a['runs']['keel'],b['runs']['keel']))
        self.assertEqual(len([g for g in current if any(x in ('RL_foot','RR_foot') for i,x in g['runs']['keel']['contacts'])]),16)
        self.assertEqual([g['scene'] for g in read('regression')['rows']],
                         [g['scene'] for g in previous.read('regression')['rows']])
        self.assertEqual(read('history'),previous.read('history'))

    def test_admission(self):
        failures=[]
        for split in SETS:
            o=read(split)
            self.assertEqual(o['lock'],digest())
            self.assertEqual(describe(o['rows'],split.endswith('brake')),o['stats'])
            for row in o['rows']:
                if split in ('test','stress'):
                    self.assertEqual(tuple(row['runs']),ARMS)
                    for event in row['runs']['shared']['actions']:
                        for stage in ('extend','tuck','recover'):
                            self.assertEqual(event.get(stage+'Rear'),event.get(stage+'Front'))
                r=row['runs']['vault']
                if split.endswith('brake'):
                    if row['hold']['held']:
                        self.assertEqual(row['hold']['seconds'],6.)
                        self.assertGreater(row['hold']['minGap'],0.)
                    else:failures.append(row['scene']['name'])
                elif not r['fast']:failures.append(row['scene']['name'])
                for run in row['runs'].values():
                    if run['fast']:
                        self.assertEqual(run['state'],'finish')
                        self.assertFalse(run['contacts'] or run['brake'])
                        self.assertLess(abs(run['end']['y']),.29)
                        for bar in run['rails']:
                            self.assertTrue(bar['speed']>=1.8 and bar['air']>100 and bar['gap']>0
                                            and bar['over'] and bar['airAtCentre'])
                    if run['brake'] and run['brake']['safe']:
                        b=run['brake']
                        self.assertEqual(run['state'],'veto')
                        self.assertTrue(b['duration']==2. and b['margin']>0. and b['rest']>=.4)
        self.assertEqual(sorted(failures),sorted(r['name'] for r in read('failures')))

    def test_paired_metrics(self):
        rows=read('test')['rows']+read('stress')['rows']
        self.assertEqual(len(rows),224)
        summary=read('summary')
        stats=describe(rows)
        for k,v in stats.items():
            logged=summary['all'][k].copy()
            holm=logged.pop('holm',None)
            self.assertEqual(v,logged)
            if k in PRIMARY:self.assertGreaterEqual(holm,v['p'])
            else:self.assertIsNone(holm)
        self.assertEqual(summary['accuracy'],accuracy(rows))
