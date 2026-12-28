"""Reproducibility and transfer tests for Pulse."""
import json
import math
from pathlib import Path
import subprocess
import unittest
import numpy as np
from .pulse_eval import read,digest,ARMS,SIZES,describe,ROOT
from .pulse_trial import courses,create,run
from .pulse_policy import initial,SIZE,B,EDGES,SCALE
from .pulse_balance import Balance
from .pulse_build import demo
from .pulse_kinematics import linearize


class PulseTest(unittest.TestCase):
    def test_seal(self):
        self.assertEqual(read('lock'),digest())
        self.assertEqual(len(read('actor')['motor']),SIZE)
        self.assertEqual(read('actor')['motor'],read('policy')['w'])
        self.assertEqual(read('actor')['balance'],max(read('balance_fit')['options'],key=lambda v:v['quality'])['balance'])
        self.assertEqual(read('policy')['w'],max(read('candidates')[1:],key=lambda v:v['quality'])['w'])
        self.assertEqual(read('kinematics'),linearize().tolist())
        self.assertEqual(len(read('history')),72)
        self.assertTrue(all(s=='finish' for _,s in read('history')))

    def test_gradient(self):
        # Independently reconstruct all updates without accelerated BLAS.
        net=initial()
        rng=np.random.default_rng(176021)
        scale=np.ones(SIZE)
        scale[:3]=(.65,.42,.5)
        scale[3:3+B*6]=.55
        scale[-4:]=2.
        difficult=set()
        candidates=read('candidates')
        history=read('training')
        self.assertEqual(len(history),48)
        for epoch,t in enumerate(history):
            if epoch%6==0:
                np.testing.assert_allclose(net,candidates[epoch//6]['w'],atol=1.e-12,rtol=0)
            ids=rng.choice(96,10,replace=False).tolist()
            ids+=rng.choice(sorted(difficult) or list(range(1,96,3)),6).tolist()
            self.assertEqual(ids,t['ids'])
            noise=rng.normal(size=(16,SIZE))
            dr=[]
            for i,(a,b) in zip(ids,t['returns'],strict=True):
                if not a[2] or not b[2]:difficult.add(i)
                dr.append(math.tanh((a[0]-b[0])/.8))
            g=(np.array(dr)[:,None]*noise).mean(0)
            net+=scale*(.055-.034*epoch/48)*g/max(.05,np.std(g))
        np.testing.assert_allclose(net,candidates[-1]['w'],atol=1.e-12,rtol=0)

    def test_splits(self):
        seen=set()
        for part,n in dict(train=96,dev=24,**SIZES).items():
            for scene in courses(part,n):
                key=json.dumps(scene['sequence'],sort_keys=True)
                self.assertNotIn(key,seen)
                seen.add(key)
        self.assertNotIn(json.dumps(demo()['sequence'],sort_keys=True),seen)
        self.assertEqual(len(read('balance_fit')['log']),20)
        self.assertTrue(all(name.startswith('train') for row in read('balance_fit')['log'] for name in row['rows']))

    def test_js(self):
        from .pulse_env import tick
        # All inputs that reach the web policy are restricted to the sensor packet.
        class Probe(Balance):
            def update(self,*a):
                self.events.append([a[0],*a[1:3],*[list(v) for v in a[3:]],*self.lateral])
                return super().update(*a)
        row=demo()
        a=Probe(read('actor'),row['speed'],'pulse')
        a.events=[]
        s=create(row)
        original=s.p.advance
        outputs=[]
        def advance(base,d,bus,**kw):
            outputs.append([*d,*kw['leg_offsets'].reshape(-1),kw['steer']])
            return original(base,d,bus,**kw)
        s.p.advance=advance
        for i in range(140):
            a.lateral=(s.sensors.travel[1],s.sensors.velocity[1])
            self.assertIsNone(tick(s,a)[0])
        self.assertTrue(any(abs(x[1])>.1 for x in outputs))
        js="""import fs from 'node:fs';
import {Pulse} from './pulse_policy.js';
const {net,events}=JSON.parse(fs.readFileSync(0,'utf8')),actor=new Pulse(net);
console.log(JSON.stringify(events.map(event=>{const a=actor.update(...event);return [...a.delta,...a.legs,a.steer]})));"""
        net=dict(**read('actor'),edges=EDGES,scale=SCALE.tolist(),fk=read('kinematics'),goal=row['speed'])
        values=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],cwd=ROOT.parent.parent,
                        input=json.dumps(dict(net=net,events=a.events)),text=True))
        np.testing.assert_allclose(outputs,values,atol=1.e-11,rtol=0.)

    def test_logs(self):
        allrows=[]
        for stage,n in SIZES.items():
            records=read(stage)
            self.assertEqual(read('lock'),records['lock'])
            rows=records['rows']
            self.assertEqual(records['stats'],describe(rows))
            for scene,g in zip(courses(stage,n),rows,strict=True):
                self.assertEqual(scene,g['scene'])
                self.assertEqual(set(ARMS),set(g['runs']))
                for k,r in g['runs'].items():
                    self.assertEqual(r['state']=='collision',bool(r['contacts']))
                    if r['passed']:
                        self.assertGreaterEqual(r['end']['x'],scene['sequence'][-1]['x']+2.95)
                        self.assertLess(abs(r['end']['y']),.29)
                        self.assertLessEqual(r['end']['t'],24*len(scene['sequence'])+6)
                    valid=all(l['speed'] is not None and l['speed']>=1.8 and l['over'] and
                              l['airAtCentre'] and l['air']>100 and l['gap']>0 for l in r['rails'])
                    self.assertEqual(r['fast'],r['passed'] and valid)
            allrows+=rows
        self.assertEqual(read('summary')['total'],describe(allrows))
        self.assertEqual(sum(not r['fast'] for g in allrows for r in g['runs'].values()),len(read('failures')))

    def test_replay(self):
        scenes={r['scene']['name']:r for name in (*SIZES,'moving') for r in read(name)['rows']}
        replay=read('replay')
        self.assertEqual(replay['lock'],read('lock'))
        for row in replay['rows']:
            scene=scenes[row['scene']['name']]
            self.assertEqual(scene['scene'],row['scene'])
            for t in row['tracks']:
                ref=scene['runs'][t['policy']]
                self.assertEqual(ref['state'],t['state'])
                self.assertEqual(ref['rails'],t['rails'])
                self.assertAlmostEqual(ref['end']['t'],t['seconds'])
                self.assertAlmostEqual(ref['end']['joules'],t['batteryJ'])

    def test_moving(self):
        import hashlib
        from . import pulse_moving as moving
        runlog=read('moving')
        self.assertEqual(runlog['lock'],digest())
        self.assertEqual(runlog['protocol'],hashlib.sha256(Path(moving.__file__).read_bytes()).hexdigest())
        for scene,g in zip(moving.samples(),runlog['rows'],strict=True):
            self.assertEqual(scene,g['scene'])
            self.assertEqual(set(g['runs']),set(moving.MODES))
            for ref in g['runs'].values():
                self.assertEqual(ref['state']=='collision',bool(ref['contacts']))
                if ref['passed']:
                    self.assertGreaterEqual(ref['end']['x'],sum(scene['motion'][:2])+2.95)
                    self.assertLess(abs(ref['end']['y']),.29)
                l,=ref['rails']
                self.assertEqual(ref['fast'],ref['passed'] and l['speed']>=1.8 and l['over'] and
                                 l['airAtCentre'] and l['air']>100 and l['gap']>0)

    def test_balance_updates(self):
        data=read('balance_fit')
        rng=np.random.default_rng(782301)
        train=[s['name'] for s in courses('train',96) if len(s['sequence'])>1]
        out=np.zeros(36)
        scale=np.tile(np.repeat([1.,.24,.24],6),2)
        for i,event in enumerate(data['log']):
            if i%5==0:
                np.testing.assert_allclose(out,data['options'][i//5]['balance'],atol=1.e-12,rtol=0)
            z=rng.normal(size=(8,36))
            self.assertEqual(event['rows'],[train[k] for k in rng.choice(len(train),8,replace=False)])
            weights=np.array([math.tanh(2*(a[0]-b[0])) for a,b in event['scores']])
            grad=(weights[:,None]*z).mean(axis=0)
            out+=scale*(.043-.028*i/20)*grad/max(.08,np.std(grad))
        np.testing.assert_allclose(out,data['options'][-1]['balance'],atol=1.e-12,rtol=0)

    def test_audit(self):
        log=read('audit')
        self.assertEqual(log['lock'],digest())
        rows=[g for s in (*SIZES,'moving') for g in read(s)['rows']]
        for g,a in zip(rows,log['rows'],strict=True):
            self.assertEqual(g['scene']['name'],a['name'])
            self.assertEqual(g['runs']['pulse']['state'],a['state'])
            self.assertEqual(bool(a['veto']),a['state']=='veto')
            self.assertEqual(len(a['starts']),len(g['runs']['pulse']['actions']))
            self.assertLessEqual(a['frames'],50*len(a['starts']))
