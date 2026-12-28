"""Paired from-rest checks for recovery effectiveness, wheel authority and recent history."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import unittest
import numpy as np

from .grip_effect import Effect,model,signatures
from .effect_cases import ROOT,archive,GUARDS,audit,independent,SEED,KEYS
from .test_settle import aggregate,summary
from .effect_probe import fit,OBS
from .grip_effect import predict,prepare
from .test_phase import comparison
from .phase_diagnostics import compare
from .select_phase import save


def run(c,disable=None):
    result,e=audit(c,Effect,disable=disable)
    return dict(c,current=result,after=e)


def ablate(pool):
    data=json.loads((ROOT/'blind.json').read_text())
    assert data['weights']==signatures()
    rows=data['rows']
    outputs={}
    for key in ('history','value','timing','posture','drive'):
        reports=[]
        for r,v in zip(rows,pool.map(partial(run,disable=key),rows),strict=True):
            r[key]=v['current']
            reports.append(dict(name=r['name'],current=v['current'],after=v['after']))
        outputs[key]=dict(events=aggregate([r['after'] for r in reports]),rows=reports)
        print(key,sum(r[key]['passed'] for r in rows),flush=True)
    arms=('previous','current','history','value','timing','posture','drive')
    save(ROOT/'ablation.json',dict(weights=signatures(),variants=outputs,summary=comparison(rows,arms)))


def execute(a):
    fingerprint=signatures()
    model()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.split=='ablation':return ablate(pool)
        blind=a.split=='blind'
        old=json.loads((a.work/('independent.json' if blind else 'development.json')).read_text())
        src=list(independent()) if blind else list(archive().values())
        for c,r in zip(src,old,strict=True):
            assert all(c[k]==r[k] for k in (*KEYS,'name'))
        if not blind:
            targets=[k for k,c in archive().items() if c['loss']]
            lookup={r['name']:r for r in old}
            old=[lookup[k] for k in targets+GUARDS]
        rows=list(pool.map(run,old))
        groups={'all':summary(rows)}
        if blind:
            for family in ('fresh','moving'):
                groups[family]=summary([r for r in rows if r['group']==family])
            groups['all']['ci']=compare(rows,'previous')
        else:
            groups['losses']=summary(rows[:len(targets)])
            groups['guards']=summary(rows[len(targets):])
        assert fingerprint==signatures()
        info=dict(reference='6aef55b',weights=fingerprint,groups=groups,rows=rows)
        if blind:info['seeds']=[SEED,SEED+1]
        save(ROOT/(a.split+'.json'),info)
        print(a.split,{k:(v['previous']['passed'],v['current']['passed'],v['current']['active4'])
                       for k,v in groups.items()},flush=True)


class EffectTests(unittest.TestCase):
    def test_pairs(self):
        for f in ('focus','blind'):
            d=json.loads((ROOT/(f+'.json')).read_text())
            self.assertEqual(d['weights'],signatures())
            self.assertEqual(d['groups']['all'],summary(d['rows'])|({'ci':compare(d['rows'],'previous')} if f=='blind' else {}))
            for c in d['rows']:
                a=c['after']
                self.assertLessEqual(a['exits']+a['forced'],a['entered'])
                self.assertLessEqual(a['rapid'],a['exits'])
                self.assertLessEqual(a['frames'],8*a['exits'])
                self.assertLessEqual(a['changes'],a['checks'])

    def test_hard_coverage(self):
        data=json.loads((ROOT/'training.json').read_text())
        used={k for e in data['epochs'] for k in e['names']}
        self.assertEqual(len(data['hard']),8)
        self.assertTrue(set(data['hard'])<=used)
        self.assertEqual(len(list(independent())),192)

    def test_ablation(self):
        d=json.loads((ROOT/'ablation.json').read_text())
        self.assertEqual(d['weights'],signatures())
        for k,v in d['variants'].items():
            self.assertEqual(len(v['rows']),192)
            self.assertEqual(v['events'],aggregate([r['after'] for r in v['rows']]))

    def test_manual_handoff(self):
        from .drive_server import Session
        s=Session('stairs_80',stair_policy='effect')
        self.assertIsInstance(s.grip,Effect)
        for i in range(370):
            t=i*.02
            s.command(dict(speed=max(.48,min(.75,.75-(t-2.1)*.23))),t)
            s.step(t)
            if s.grip.in_recovery:break
        self.assertTrue(s.snapshot()['recoveryControl']['active'])
        s.command(dict(speed=-.10),t+.02)
        s.step(t+.02)
        state=s.snapshot()['recoveryControl']
        self.assertFalse(state['valid'] or state['landing'] or state['active'])
        self.assertEqual(state['ready'],0.)
        np.testing.assert_array_equal(s.grip.phase_filter,0.)

        self.assertFalse(s.grip.recent)
        self.assertEqual((state['lag'],state['effect'],state['gain']),(0.,0.,0.))

    def test_probe_replay(self):
        d=json.loads((ROOT/'probes.json').read_text())
        self.assertEqual(len(d['rows']),120)
        self.assertEqual(len(set((c['name'],c['prefix']) for c in d['rows'])),120)
        fitted=prepare(fit(d['rows']))
        _,stored=model()
        for x,y in zip(fitted,stored,strict=True):np.testing.assert_allclose(x,y,atol=1.e-10)
        for r in d['rows']:
            self.assertEqual(len(r['obs']),len(OBS))
            self.assertTrue((abs(predict(r['obs'],fitted))<=1.).all())

    def test_recent_history(self):
        a=Effect()
        a.contact_phase=(1.,0.)
        a.slip_pair=(0.,0.)
        a.share=.45
        x=np.zeros(22)
        for e in [.75]*7+[.1]*12:a.duration_score(.1,x,.1,0.,e)
        self.assertAlmostEqual(a.effect_lag,.024)
        self.assertEqual(len(a.recent),12)
        a.clear_settle()
        self.assertIsNone(a.effect_obs)
        self.assertEqual(a.effect_lag,0.)

    def test_locked(self):
        d=json.loads((ROOT/'refinement.json').read_text())
        self.assertEqual(d['action'],model()[0].tolist())
        self.assertEqual(d['selected']['n'],len(archive()))
        self.assertEqual(len(d['candidates']),48)

    def test_held_out_interventions(self):
        from .effect_diagnostics import accuracy
        d=json.loads((ROOT/'diagnostics.json').read_text())
        self.assertEqual(d['weights'],signatures())
        labels={r['name'] for r in d['rows']}
        self.assertEqual(len(labels),96)
        self.assertTrue(labels.isdisjoint(archive()))
        self.assertTrue(labels<={c['name'] for c in independent()})
        self.assertEqual(accuracy(d['rows']),d['independent'])
        old=json.loads((ROOT/'probes.json').read_text())['rows']
        self.assertEqual(accuracy(old,True),d['development'])

    def test_split_domains(self):
        d=json.loads((ROOT/'training.json').read_text())
        train=[c for e in d['epochs'] for c in (e['ramp'],e['neighbour'])]
        held_out={json.dumps(c['domain'],sort_keys=True) for c in independent()}
        self.assertFalse(held_out.intersection(json.dumps(c['domain'],sort_keys=True) for c in train))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('split',choices=('focus','blind','ablation'))
    p.add_argument('--workers',type=int,default=4)
    execute(p.parse_args())
