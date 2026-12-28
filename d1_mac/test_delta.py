"""Paired treatment fidelity, continuous controller limits and locked Delta comparisons."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from .delta_cases import cases, archive, FOCUS
from .delta_samples import NEUTRAL, run, fork
from .delta_eval import evaluate, groups, check_splits, read, ablation, DISABLE
from .delta_probe import summarize, prefix
from .grip_delta import (Delta, ACTIONS, MEMBERS, BASIS, FEATURES, predict, optimize,
                         signatures, model, validate, physical, ROOT)


class CounterfactualTests(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(check_splits(),711)
        self.assertTrue(set(FEATURES).isdisjoint(('name','mu','domain','index','seed','outcome')))
        self.assertEqual([c['name'] for c in cases('hard')][:2],list(FOCUS))

    def test_variance_includes_disagreement(self):
        h=np.zeros((MEMBERS,3,BASIS))
        h[:,0,0]=np.arange(MEMBERS)
        h[:,0,1]=1.
        actions=[NEUTRAL,(1.3,0.,-1.)]
        q,spread,mu,sigma=predict(h,actions,1.)
        np.testing.assert_allclose(q,[0.,1.])
        np.testing.assert_allclose(spread,0.)
        self.assertTrue(np.all(sigma>0.))
        h[0,1,0]=3.
        _,_,_,larger=predict(h,actions,1.)
        self.assertTrue(np.all(larger>sigma))
        np.testing.assert_allclose(predict(h,actions,1.7)[3],1.7*larger)

    def test_continuous_optimum_and_abstention(self):
        h=np.zeros((MEMBERS,3,BASIS))
        w=dict(calibration=1.,actor=[.1,.15,.0,.005,.0,1.])
        with patch('d1_mac.grip_delta.heads',return_value=h):
            self.assertEqual(optimize(w,())[0],NEUTRAL)
            # A concave gain with an interior optimum. High uncertainty
            # makes a neutral intervention preferable to the same proposal.
            h[:,0,1]=1.24
            h[:,0,5]=-1.
            h[:,0,6]=-1.
            h[:,0,4]=-.1
            h[:,2,0]=-5.
            act=optimize(w,())[0]
            self.assertNotIn(act,ACTIONS)
            self.assertAlmostEqual(act[0],1.3*.62,delta=.09)
            h[:,2,0]=20.
            self.assertEqual(optimize(w,())[0],NEUTRAL)
            self.assertNotEqual(optimize(w,(),'uncertainty')[0],NEUTRAL)
            self.assertIn(optimize(w,(),'discrete')[0],ACTIONS)

    def test_physical_bounds(self):
        z=np.array([[1.,-1.,1.,1.],[-1.,1.,-1.,1.],[0.,0.,1.,0.]])
        u=physical(z,1.)
        self.assertTrue((abs(u[:,:2])<=1.3).all())
        np.testing.assert_allclose(u[:,2],[.78,.22,-1.])
        self.assertGreaterEqual(u[1,2],.22)

    def test_branch_reproduction(self):
        c=next(cases('hard'))
        old=archive()[c['name']]
        row=dict(c,prior_choices=old['choices'],prior_forecasts=old['forecasts'])
        source=prefix(row,0)
        clone=fork(source)
        src=source.driver.map
        dst=clone.driver.map
        self.assertTrue(src.history)
        self.assertEqual(len(src.history),len(dst.history))
        self.assertTrue(set(src.history).isdisjoint(dst.history))
        for key,(track,samples) in dst.history.items():
            self.assertEqual(key,id(track))
            self.assertTrue(any(track is t for t in dst.tracks))
            self.assertEqual(samples,next(v for t,v in src.history.values()
                                          if np.array_equal(t,track)))
        state=run((row,[0],923))[0]
        self.assertEqual(len(state['branches']),7)
        self.assertEqual(state['branches'][0]['action'],NEUTRAL)
        self.assertEqual(state['branches'][1]['action'],ACTIONS[old['choices'][0][2]])
        self.assertEqual(state['branches'][0]['state'],old['previous']['state'])
        self.assertAlmostEqual(state['branches'][0]['total_edge'],old['previous']['upward_Ns'])
        self.assertAlmostEqual(state['branches'][1]['front_target'],old['forecasts'][0][2])
        self.assertEqual(tuple(state['obs'][-5:-2]),state['branches'][1]['action'])


class DeltaTests(unittest.TestCase):
    def test_metadata(self):
        raw=json.loads((ROOT/'policy.json').read_text())
        validate(raw)
        for patch_ in (dict(period=0),dict(base={}),dict(features=[]),dict(actor=[1.]*5+[1.1]),
                       dict(networks=[]),dict(calibration=0.),dict(center=[float('nan')]*len(FEATURES))):
            with self.assertRaises(ValueError):
                validate(dict(raw,**patch_))
        with self.assertRaises(ValueError):
            Delta(disable='other')

    def test_rollout_matches_frozen(self):
        for c,r in zip(list(cases('hard'))[:2],read('hard')[:2],strict=True):
            check=evaluate(c)
            for k,v in check.items():
                self.assertEqual(v,r[k],k)
            self.assertTrue(r['choices'])
            for d in r['choices']:
                self.assertEqual(len(d),14)
                self.assertTrue(np.isfinite(d).all())
                self.assertTrue(d[4]>=0. and d[13]>0.)
            # The neutral arm must reproduce Blend at the actuator layer.
            neutral=evaluate(c,'neutral')
            ref=archive()[c['name']]
            self.assertEqual(neutral['current'],ref['previous'])
            self.assertEqual(neutral['new_force'],ref['old_force'])
            self.assertEqual(neutral['requested'],0)

    def test_stored_training(self):
        d=json.loads((ROOT/'training.json').read_text())
        train=d['states']
        self.assertEqual(len(train),d['stats']['states'])
        self.assertEqual(len({(r['name'],r['tick']) for r in train}),len(train))
        self.assertEqual(sum(len(r['branches']) for r in train),d['stats']['actions'])
        checks=json.loads((ROOT/'verified.json').read_text())
        self.assertEqual(len(checks),102)
        lookup={(r['name'],r['index']):r['branches'] for r in train}
        for name,i,k,state,n,edge in checks:
            t=lookup[name,i][k]
            self.assertEqual((t['state'],t['active'],t['total_edge']),(state,n,edge))
        dev=d['development'][d['selected']]
        self.assertEqual(dev['actor'],model()['actor'])
        self.assertEqual([r['name'] for r in dev['rows']],[c['name'] for c in cases('validation')])
        self.assertFalse({c['name'] for k in ('blind','confirm','validation','calibration')
                          for c in cases(k)} & {r['name'] for r in train})

    def test_paired_metrics(self):
        d=json.loads((ROOT/'pooled.json').read_text())
        self.assertEqual(d['weights'],signatures())
        rows=read('blind')+read('confirm')
        self.assertEqual(d['groups'],groups(rows))
        g=d['groups']['all']
        self.assertEqual(g['n'],384)
        self.assertEqual(g['paired']['rear_share']['n'],g['matched'])
        self.assertGreater(g['gates']['off_grid'],0)
        self.assertGreater(g['gates']['moved'],0)
        for r in rows:
            self.assertEqual(len(r['choices']),len(r['forecasts']))

    def test_interventions(self):
        d=json.loads((ROOT/'ablation.json').read_text())
        self.assertEqual(d['weights'],signatures())
        for r,b in zip(d['rows'],read('blind'),strict=True):
            self.assertEqual(r['current'],b['current'])
            self.assertEqual(r['forces']['current'],b['new_force'])
        self.assertEqual(d['common'],ablation(d['rows'],DISABLE))
        probe=json.loads((ROOT/'probe.json').read_text())
        self.assertEqual(probe['weights'],signatures())
        self.assertEqual(probe['summary'],summarize(probe['rows']))
        self.assertTrue(all(r['options'][0]['gain']==0. for r in probe['rows']))

    def test_all_non_neutral_choices_compared_to_reference(self):
        from .delta_interventions import inputs, summarize as summary
        d=json.loads((ROOT/'interventions.json').read_text())
        self.assertEqual(d['weights'],signatures())
        self.assertEqual(d['summary'],summary(d['rows']))
        for row,(c,i) in zip(d['rows'],inputs(),strict=True):
            self.assertEqual((row['name'],row['index']),(c['name'],i))
            self.assertEqual(row['reference']['action'],list(NEUTRAL))
            self.assertEqual(row['treatment']['action'],c['choices'][i][10:13])
            self.assertEqual(row['estimate'],c['choices'][i][3])


if __name__=='__main__':
    unittest.main()
