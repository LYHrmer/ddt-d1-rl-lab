"""Tests for the contact gate, independent force recording and paired trials."""
from copy import deepcopy
import json
from unittest.mock import patch
import unittest
import numpy as np

from .blend_samples import (FOCUS, cases, archive, ForceAudit, start, difference, Session,
                            Horizon, ROOT)
from .blend_eval import (groups, components, read, pooled, evaluate, ablation, DISABLE)
from .blend_trials import baseline
from .grip_blend import (Blend, INPUTS, GAINS, START, FORCE, gate, decide, signatures,
                         prior_signatures, validate, model)
from .horizon_samples import ARMS, branch, road, cases as old_cases
from .horizon_confirmation import routes
from .horizon_traction import measure as force_reference
from .train_blend import physical, targets, SETS, rank


def data(name):
    return json.loads((ROOT/(name+'.json')).read_text())


class Structure(unittest.TestCase):
    def test_separate_scenarios(self):
        def unique(c):
            return tuple(sorted(c['domain'].items()))
        batches={s:list(cases(s)) for s in (*SETS,'validation','blind','confirm')}
        items=sum(batches.values(),[])
        self.assertEqual(len(items),len(set(map(unique,items))))
        self.assertEqual(len(items),len({r['name'] for r in items}))
        new=sum([batches[k] for k in ('near','extra','validation','blind','confirm')],[])
        old=sum([list(old_cases(k)) for k in ('history','near','extra','validation','blind')],[])+list(routes())
        self.assertTrue(set(map(unique,new)).isdisjoint(set(map(unique,old))))
        self.assertEqual(tuple(r['name'] for r in items[:2]),FOCUS)
        self.assertEqual([len(batches[k]) for k in ('validation','blind','confirm')],[80,192,192])

    def test_independent_force_meter(self):
        c=next(cases('hard'))
        r=baseline(c)
        self.assertEqual(r['previous'],archive()[c['name']]['reference'])
        m=force_reference(c,Horizon)
        np.testing.assert_allclose(r['old_force'][:2],m['region'],rtol=1.e-12)
        self.assertTrue(0.<components(r['old_force'])['rear_share']<1.)

    def test_signed_opposition(self):
        session=Session('stairs_80')
        meter=ForceAudit()
        edges=[(-1,0.),(1,.2)]
        with patch('d1_mac.blend_samples.traction',return_value=np.array([-2.,3.])):
            meter(session.p,edges)
            meter(session.p,[(10.,0.),(12.,.2)])
        np.testing.assert_allclose(meter.j,np.array([0.,3.,2.,0.,2.])*session.p.m.opt.timestep)

    def test_traction_preferences(self):
        def sample(j):
            return dict(state=None,impulses=j,distance=.24,reverse=0.,debt=.015)
        base=sample([3.,7.,1.,1.,0.])
        self.assertGreater(physical(base),physical(sample([1.,9.,1.,1.,0.])))
        self.assertGreater(physical(base),physical(sample([3.,7.,1.,1.,1.])))
        self.assertGreater(physical(base),physical(sample([6.,7.,1.,1.,0.])))
        self.assertGreater(physical(base),physical(dict(base,state='fallen')))
        a=dict(arms=[[deepcopy(base) for _ in range(3)] for _ in ARMS])
        a['arms'][0][2]['state']='stall'
        y=targets(a)
        np.testing.assert_array_equal(y[0],0.)
        self.assertLess(y[1,0],0.)
        np.testing.assert_allclose(y.sum(1),0.,atol=1.e-12)

    def test_decision_controls(self):
        x=np.zeros(len(INPUTS))
        scores=np.zeros((3,8))
        force=np.zeros((2,8))
        w=START.copy()
        w[2]=2.
        w[3]=1.
        base=gate(x,scores,w)
        x[15]=1.
        supported=gate(x,scores,w)
        x[9]=1.
        risky=gate(x,scores,w)
        self.assertLess(base[0],supported[0])
        self.assertLess(supported[0],risky[0])
        force[:,2]=1.
        args=x,scores,force,w,0.,base
        self.assertEqual(decide(*args)[:2],(0,2))
        self.assertEqual(decide(*args,'traction')[:2],(0,0))
        self.assertEqual(decide(*args,'hold')[:2],(0,0))
        np.testing.assert_array_equal(decide(*args,'fixed')[3],base)
        np.testing.assert_array_equal(decide(*args)[3],risky)


class Frozen(unittest.TestCase):
    def test_metadata(self):
        d=model()
        self.assertEqual(d['base'],prior_signatures())
        for k,v in [('base',{}),('inputs',[]),('params',[float('nan')]*len(START)),
                    ('average',[.4,.4,.3]),('heads',{}),('period',11)]:
            with self.assertRaises(ValueError):
                validate(dict(d,**{k:v}))
        bad=deepcopy(d)
        bad['heads']['terminal'][0]=[float('nan')]*8
        with self.assertRaises(ValueError):
            validate(bad)
        record=data('training')
        j=max(range(len(record['validation'])),key=lambda i:rank(record['validation'][i]))
        self.assertEqual(j,record['selected'])
        self.assertEqual(record['validation'][j]['params'],d['params'])
        for k in SETS:
            self.assertEqual(record['sets'][k]['branches'],8*record['sets'][k]['points'])

    def test_live_driver(self):
        s=Session('stairs_80',stair_policy='blend')
        self.assertIsInstance(s.grip,Blend)
        for i in range(370):
            t=i*.02
            s.command(dict(speed=max(.48,min(.75,.75-(t-2.1)*.23))),t)
            s.step(t)
            if s.grip.decision is not None:
                break
        r=s.snapshot()['recoveryControl']
        self.assertTrue(r['deciding'])
        self.assertAlmostEqual(sum(r['blendWeights']),1.)
        self.assertEqual(len(r['tractionValues']),2)
        json.dumps(r,allow_nan=False)
        s.command(dict(speed=-.1),t+.02)
        s.step(t+.02)
        self.assertFalse(s.grip.in_recovery)
        self.assertEqual(s.grip.blend_weights,(0.,0.,0.))
        self.assertEqual(s.grip.traction_values,(0.,0.))

    def test_counterfactual_alignment(self):
        for t in data('training')['focus']:
            c=t['case']
            self.assertEqual(archive()[c['name']]['reference']['state'],t['state'])
            r=t['rows'][0]
            obs,_,metrics=branch(c,r['tick'],road(c['domain']),ARMS[r['previous']],
                                 start_session=start,extra=difference)
            self.assertEqual(list(obs),r['obs'])
            self.assertEqual(metrics,r['arms'][r['previous']])
            for z in t['rows']:
                for a in z['arms']:
                    self.assertTrue(np.all(np.diff([v['impulses'] for v in a],axis=0)>=0.))
                    self.assertTrue(a[-1]['state'])


class Results(unittest.TestCase):
    def test_force_probes(self):
        d=data('diagnostics')
        self.assertEqual(d['weights'],signatures())
        chosen=[c['name'] for c in cases('blind') if c['index']%4==0]
        self.assertEqual([r['name'] for r in d['records']],chosen)
        left,right=np.triu_indices(8,k=1)
        for i,k in enumerate(FORCE):
            summary=d['summary'][k]
            y=np.array([r['target'][i] for r in d['records']])
            p=np.array([r['predicted'][i] for r in d['records']])
            self.assertEqual(y.shape,(48,8))
            np.testing.assert_allclose(y.mean(1),0.,atol=1.e-12)
            self.assertAlmostEqual(abs(p-y).mean(),summary['mae'])
            mask=abs(y[:,left]-y[:,right])>=.2
            self.assertEqual(int(mask.sum()),summary['pairs'])
            correct=(y[:,left]-y[:,right])*(p[:,left]-p[:,right])>0.
            self.assertEqual(int((correct&mask).sum()),summary['correct'])

    def test_reports(self):
        for stage in ('hard','near','blind','confirm'):
            rows=read(stage)
            self.assertEqual(groups(rows),data(stage)['groups'])
            for r in rows:
                counts=np.zeros((2,len(GAINS)),int)
                for pose,mode,*values in r['choices']:
                    counts[pose,mode]+=1
                    self.assertAlmostEqual(sum(values[:3]),1.)
                    self.assertGreater(min(values[:3]),0.)
                    self.assertTrue(all(-1.<=v<=1. for v in values[3:5]))
                self.assertEqual(counts.tolist(),r['decisions'])
        self.assertEqual(pooled(),data('pooled'))
        self.assertGreater(min(data('pooled')['groups']['all']['gates']['all']['std']),1.e-3)

    def test_reproduction(self):
        for r,c in zip(read('hard')[:2],list(cases('hard'))[:2],strict=True):
            self.assertEqual(evaluate(baseline(c)),r)

    def test_ablations(self):
        d=data('ablation')
        self.assertEqual(d['weights'],signatures())
        self.assertEqual(d['common'],ablation(d['rows']))
        for ref,r in zip(read('blind'),d['rows'],strict=True):
            self.assertEqual((ref['name'],ref['current'],ref['new_force']),
                             (r['name'],r['current'],r['forces']['current']))
            self.assertFalse(np.asarray(r['counts']['hold'])[:,1:].any())
        for k in DISABLE:
            self.assertTrue(any(r[k]!=r['current'] for r in d['rows']))

    def test_terminal_traction_ablation(self):
        d=data('terminal')
        self.assertEqual(d['weights'],signatures())
        self.assertEqual(d['common'],ablation(d['rows'],('terminal',)))
        for ref,r in zip(read('blind'),d['rows'],strict=True):
            self.assertEqual((ref['name'],ref['current'],ref['new_force']),
                             (r['name'],r['current'],r['forces']['current']))
        self.assertTrue(any(r['terminal']!=r['current'] for r in d['rows']))
