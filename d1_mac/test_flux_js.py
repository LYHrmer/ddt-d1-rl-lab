"""Replay OEM MuJoCo sensor packets through the browser actor, comparing every tick."""
import json
import subprocess
import unittest

import numpy as np

from .flux_policy import ROOT
from .flux_trial import BASE, demo, prior, run
from .pulse_policy import EDGES, SCALE


NODE = """
import fs from 'node:fs';
import {Flux} from './flux_policy.js';
const {net,packets}=JSON.parse(fs.readFileSync(0,'utf8'));
const a=new Flux(net);
const data=packets.map(packet=>{
  const cmd=a.update(...packet);
  return {
    state:[a.tick,a.stage,a.updates,a.actions.length,a.reason,a.veto],
    values:[...cmd.delta,...cmd.legs,cmd.steer,a.phase,a.velocity,a.acc,a.shift,
            ...a.memory,...a.support,...a.com,...a.rates],
  };
});
if(a.actions.some(action=>action!=='jump'))throw Error('Unexpected action');
if(!data.every(row=>row.values.every(Number.isFinite)))throw Error('Non-finite Flux output');
console.log(JSON.stringify(data));
"""


class FluxBrowserTest(unittest.TestCase):
    def check_trace(self,scene,weights):
        packets=[]
        values=[]
        states=[]

        def install(session,actor,first):
            if not first:
                return
            update=actor.update

            def capture(view,pos,v,rot,gyro,q,rate):
                # Copy mutable arrays before the physical step, including IMU and encoders.
                packets.append([view,pos,v,*[list(x) for x in (rot,gyro,q,rate)],*actor.lateral])
                delta,legs,steer=update(view,pos,v,rot,gyro,q,rate)
                states.append([actor.tick,actor.stage,actor.updates,len(actor.events),
                               actor.reason,actor.veto])
                values.append([*delta,*legs.ravel(),steer,actor.phase,actor.velocity,actor.acc,
                               actor.shift,*actor.memory,*actor.support,*actor.com,delta[2],delta[5]])
                return delta,legs,steer
            actor.update=capture

        result=run(scene,weights,trace=install,detail=True)
        net=dict(BASE,edges=EDGES,scale=SCALE.tolist(),fk=prior('kinematics'),
                 goal=scene['speed'],flow=list(weights))
        output=json.loads(subprocess.check_output(
            ['node','--input-type=module','-e',NODE],cwd=ROOT.parent.parent,text=True,
            input=json.dumps(dict(net=net,packets=packets),allow_nan=False)))
        self.assertEqual(states,[x['state'] for x in output])
        np.testing.assert_allclose(values,[x['values'] for x in output],atol=1.e-10,rtol=0)
        return result

    def test_moving_chain(self):
        weights=json.loads((ROOT/'actor.json').read_text())['w']
        row=demo()
        result=self.check_trace(row,weights)
        self.assertTrue(result['fast'])
        events=result['actions']
        self.assertEqual(len(events),len(row['sequence']))
        self.assertGreaterEqual(len(events),3)
        self.assertGreater(len({e['stages']['push'] for e in events}),1)
        for event in events:
            self.assertEqual(list(event['stages']),['load','push','tuck','extend','recover'])
            self.assertGreater(event['updates'],0)
            self.assertIn('duration',event)

    def test_guard(self):
        weights=json.loads((ROOT/'actor.json').read_text())['w']
        row=demo()
        row['sequence'][0]['h']=.18
        result=self.check_trace(row,weights)
        self.assertEqual(result['state'],'veto')
        self.assertEqual(result['reason'],'landing')
        self.assertFalse(result['actions'])

    def test_rough_lateral_feedback(self):
        # Exercise the lateral and roll channels on one previously seen training
        # scenario with asymmetric slopes, external impulses and a camera dropout.
        from .flux_course import courses
        row=next(scene for scene in courses('train') if scene['group']=='rough')
        weights=json.loads((ROOT/'actor.json').read_text())['w']
        self.assertTrue(row['surfaces'] and row['impulses'] and row['miss'])
        # The final stage preserves all 48 parent parameters.
        parent=json.loads((ROOT/'adapt.json').read_text())['parent']['w']
        self.assertEqual(len(parent),48)
        self.assertEqual(len(weights),80)
        self.assertEqual(parent,weights[:48])
        for checkpoint in (parent,weights):
            with self.subTest(size=len(checkpoint)):
                self.check_trace(row,checkpoint)
