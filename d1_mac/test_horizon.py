"""Check multi-window labels, paired interventions, temporal state and reporting."""
from copy import deepcopy
import json
import unittest
import numpy as np
from .drive_server import Session
from .grip_horizon import (Horizon, ROOT, START, INPUTS, WINDOWS, validate, model, signatures,
                           choose, prior_signatures)
from .horizon_samples import ARMS, cases, branch, road, TICKS, FOCUS
from .horizon_eval import (groups, validate as check_inputs, comparison, reference, evaluate_case)
from .horizon_diagnostics import summary
from .horizon_traction import check as check_forces, report as force_report
from .horizon_confirmation import routes, report as confirm_report, active_choice, pooled
from .train_horizon import changes, labels, rank


def data(key):
    return json.loads((ROOT/(key+'.json')).read_text())


class Structure(unittest.TestCase):
    def test_separate_inputs(self):
        def key(c):
            return json.dumps(c['domain'],sort_keys=True)
        groups = [{key(c) for c in cases(g)} for g in ('history','near','extra','validation','blind')]
        self.assertEqual(list(map(len,groups)),[51,49,96,80,192])
        self.assertEqual(len(set.union(*groups)),468)
        self.assertEqual(len(list(cases('probe'))),48)
        self.assertTrue({key(c) for c in cases('probe')} < groups[-1])

    def test_horizon_locality(self):
        def sample(t):
            return dict(state=None,ticks=t,tilt=.05,rate=.1,peak=.09,debt=0.,reverse=0.,
                        rmse=.13,distance=.55*t*.02,edge=10.,active=2)
        r = dict(arms=[[sample(j) for j in (20,60,150)] for _ in ARMS])
        for a in r['arms']:
            a[-1]['state']='finish'
        d = deepcopy(r)
        d['arms'][3][-1].update(state='fallen',active=1)
        d['arms'][3][0]['rmse']=.01
        a,b = labels(r),labels(d)
        np.testing.assert_array_equal(a[1],b[1])
        self.assertGreater(b[0,3],0)
        self.assertLess(b[2,3],0)
        self.assertEqual(changes(d),(True,True,True))
        self.assertTrue(np.isfinite(b).all())

    def test_horizon_and_balance_effects(self):
        x = np.zeros(len(INPUTS))
        z = np.zeros((3,8))
        z[0,2],z[1,1],z[2,3] = .55,.5,.9
        original = z.copy()
        for key,k in [('short',2),('medium',1),('complete',3)]:
            p,j,_,h = choose(x,z,START,0.,key)
            self.assertEqual((p,j),(0,k))
            np.testing.assert_allclose(h,z[:,k])
        np.testing.assert_array_equal(z,original)
        z[:]=0.
        z[:,3]=.10
        self.assertEqual(choose(x,z,START,-1.,'no_balance')[1],3)
        self.assertNotEqual(choose(x,z,START,-1.)[1],3)
        self.assertEqual(choose(x,z,START,0.)[1],3)


class Frozen(unittest.TestCase):
    def test_metadata(self):
        d = model()
        self.assertEqual(d['base'],prior_signatures())
        for key,value in [('period',11),('heads',{}),('params',[float('nan')]*10),('base',{})]:
            with self.assertRaises(ValueError):
                validate(dict(d,**{key:value}))
        bad = deepcopy(d)
        bad['heads'][WINDOWS[1]][0] = [len(INPUTS),0.,[0.]*8,[0.]*8]
        with self.assertRaises(ValueError):
            validate(bad)
        record = data('training')
        candidates = record['validation']
        choice = max(range(len(candidates)),key=lambda j:rank(candidates[j]))
        self.assertEqual(choice,record['selected'])
        self.assertEqual(candidates[choice]['params'],d['params'])

    def test_driver(self):
        s = Session('stairs_80',stair_policy='horizon')
        self.assertIsInstance(s.grip,Horizon)
        for i in range(370):
            t=i*.02
            s.command(dict(speed=max(.48,min(.75,.75-(t-2.1)*.23))),t)
            s.step(t)
            if s.grip.decision is not None:
                break
        g=s.grip
        a=s.snapshot()['recoveryControl']
        self.assertTrue(a['deciding'])
        self.assertEqual(g.allocation,a['allocation'])
        self.assertEqual(len(a['horizons']),3)
        self.assertTrue(all(abs(u)<=1 for u in a['horizons']))
        self.assertEqual(sum(map(sum,g.counts)),1)
        json.dumps(a,allow_nan=False)
        s.command(dict(speed=-.1),t+.02)
        s.step(t+.02)
        self.assertFalse(g.in_recovery)
        self.assertEqual((g.mode,g.recent_bias,g.horizons),(0,0.,(0.,0.,0.)))

    def test_actual_horizons(self):
        d = data('diagnostics')
        self.assertEqual(d['weights'],signatures())
        self.assertEqual(summary(d['rows']),d['metrics'])
        for trial in d['development']:
            c = trial['case']
            for r in trial['rows']:
                self.assertEqual(len(r['arms']),8)
                for arms in r['arms']:
                    self.assertTrue(arms[-1]['state'])
                    for j,t in enumerate(TICKS):
                        self.assertEqual(arms[j]['ticks'],min(t,arms[-1]['ticks']))
                        if arms[j]['ticks']<t:
                            self.assertEqual(arms[j],arms[-1])
            row=trial['rows'][0]
            for i in (row['previous'],(row['previous']+3)%8):
                obs,_,z=branch(c,row['tick'],road(c['domain']),ARMS[i])
                np.testing.assert_allclose(obs,row['obs'],atol=1.e-8)
                self.assertEqual(z,row['arms'][i])


class Results(unittest.TestCase):
    def test_pooled_frozen_policies(self):
        result=pooled()
        self.assertEqual(data('pooled'),result)
        self.assertEqual(result['groups']['all']['n'],384)
        self.assertNotIn('active',result['groups']['all'])

    def test_confirmation(self):
        d = data('confirmation')
        self.assertEqual(d['weights'],signatures())
        self.assertEqual((d['index'],tuple(d['params'])),active_choice())
        self.assertEqual(tuple(Session('stairs_80',stair_policy='horizon-active').grip.params),
                         tuple(d['params']))
        for r,c in zip(d['rows'],routes(),strict=True):
            self.assertEqual({k:r[k] for k in c},c)
        self.assertEqual(d['groups'],confirm_report(d['rows']))

    def test_unchanged_wheels_control(self):
        d = data('control')
        self.assertEqual(d['weights'],signatures())
        for r,b in zip(d['rows'],data('blind')['rows'],strict=True):
            self.assertEqual((r['name'],r['current']),(b['name'],b['current']))
        self.assertEqual(d['common'],comparison(d['rows'],('current','hold')))

    def test_measured_propulsion(self):
        f = data('traction')
        self.assertEqual(f['weights'],signatures())
        check_forces(f['rows'])
        rows = [r for r in f['rows'] if r['name'] not in FOCUS]
        self.assertEqual([r['name'] for r in rows],[c['name'] for c in cases('probe')])
        self.assertEqual(f['metrics'],force_report(rows))
        for r in f['rows']:
            for key in ('previous','current'):
                a = r[key]
                self.assertTrue(np.all(np.asarray(a['recovery'])>=0))
                self.assertTrue(np.all(np.asarray(a['region'])>=np.asarray(a['recovery'])))

    def test_compare(self):
        for split in ('history','blind'):
            d = data(split)
            self.assertEqual(d['weights'],signatures())
            check_inputs(d['rows'],split)
            self.assertEqual(groups(d['rows'],split=='blind'),d['groups'])
            for r in d['rows']:
                counts = np.zeros((2,4),int)
                for p,k,*values in r['choices']:
                    counts[p,k]+=1
                    self.assertEqual(len(values),3)
                    self.assertTrue(all(abs(z)<=1. for z in values))
                self.assertEqual(r['decisions'],counts.tolist())
        for c,r in zip(list(cases('history'))[:2],data('history')['rows'][:2],strict=True):
            self.assertEqual(evaluate_case(reference(c)),r)

    def test_ablation(self):
        a = data('ablation')
        self.assertEqual(a['weights'],signatures())
        arms = ('current','short','medium','complete','no_balance')
        self.assertEqual(a['common'],comparison(a['rows'],arms))
        for ref,r in zip(data('blind')['rows'],a['rows'],strict=True):
            self.assertEqual((ref['name'],ref['current']),(r['name'],r['current']))
        for k in arms[1:]:
            self.assertTrue(any(r[k]!=r['current'] for r in a['rows']))
