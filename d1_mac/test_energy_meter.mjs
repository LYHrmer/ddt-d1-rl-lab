// node d1_mac/test_energy_meter.mjs SITE
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {native,wasm} from './nav_test_bridge.mjs';
import {EnergyMeter} from './drive_wasm.js';

function close(a,b,eps=1e-8){
  assert.ok(Math.abs(a-b)<=eps*Math.max(1,Math.abs(b)),a+' vs '+b);
}

// A +10 W and a -10 W wheel cannot cancel with recovery disabled.
const m={opt:{cone:1},nu:16,actuator_gear:new Float64Array(96),
         jnt_dofadr:new Int32Array(16),actuator_trnid:new Int32Array(32)};
for(let i=0;i<16;i++){m.actuator_gear[6*i]=1;m.jnt_dofadr[i]=6+i;m.actuator_trnid[2*i]=i}
const d={qfrc_actuator:new Float64Array(22),actuator_velocity:new Float64Array(16),ncon:0};
const dummy={m,d,wheels:[]};
d.qfrc_actuator[9]=d.qfrc_actuator[13]=2;
d.actuator_velocity[3]=5;d.actuator_velocity[7]=-5;
for(const regen of [0,.5,1]){
  const meter=new EnergyMeter(dummy,{regen});
  meter.record(dummy);
  const e=meter.snapshot();
  close(e.wheelPositiveElectricJ,(10+1+.1+.2+2*.2)*.002);
  close(e.wheelNegativeElectricJ,(10-1-.1-.2)*.002);
  close(e.electricJ,e.positiveElectricJ-regen*e.negativeElectricJ);
  close(e.legJ,12*.12*.002);
}

// Cross-check solver tangents against a separate rigid body contact velocity
// and mj_contactForce calculation, with the original trajectory unaltered.
execFileSync(process.env.PYTHON||'.venv_mac/bin/python',['-c',`
import numpy as np
import mujoco as mj
from d1_mac.drive_server import Session
from d1_mac.energy_meter import signed_net_j
s=Session('nav_hub',challenge='linkHub')
p=s.p
record=s.sensors.record
loss=0.
def sample(p,a):
    global loss
    d=p.d
    np.testing.assert_allclose(d.qfrc_actuator[6:22],d.actuator_force,atol=1e-12)
    for i,c in enumerate(d.contact):
        if c.efc_address<0 or c.dim<3:
            continue
        a1,a2=c.geom
        if a2 in p.w:
            a1,a2=a2,a1
        if a1 not in p.w or p.m.geom_bodyid[a2]!=0:
            continue
        b=p.m.geom_bodyid[a1]
        omega=d.cvel[b,:3]
        vel=d.cvel[b,3:]+np.cross(omega,c.pos-d.subtree_com[p.m.body_rootid[b]])
        local=c.frame.reshape(3,3)@vel
        f=np.empty(6)
        mj.mj_contactForce(p.m,d,i,f)
        loss+=abs(local[1:]@f[1:3])*.002
    record(p,a)
s.sensors.record=sample
for i in range(60):
    s.command(dict(speed=.55,yaw_rate=.65),p.tick*.02)
    s.step(p.tick*.02)
e=s.snapshot()['energy']
assert loss>0 and abs(loss-e['slipJ'])<1e-8
assert abs(signed_net_j(e)-e['positiveElectricJ']+e['negativeElectricJ'])<1e-8
`]);

const challenge='linkHub';
async function run(sim,surfaceMu){
  const send=cmd=>sim.send({challenge,...cmd});
  let p=await send({reset:true,surfaceMu});
  const initial=p.energy;
  assert.ok(initial&&Object.values(initial).every(x=>x===0));
  for(const [n,cmd] of [[16,{speed:.8}],[12,{speed:.55,yaw_rate:.65}],[12,{speed:0}]]){
    for(let i=0;i<n;i++){
      p=await send(cmd);
      const e=p.energy;
      close(e.elapsedS,p.t);
      close(e.electricJ,e.wheelJ+e.legJ);
      close(e.electricJ,e.positiveElectricJ);
      close(e.positiveJ,p.workJ);
      close(e.electricJ-e.negativeElectricJ,e.positiveJ-e.negativeJ+e.copperJ+e.speedLossJ+e.idleJ);
    }
  }
  assert.ok(Object.values(initial).every(x=>x===0));
  assert.ok(p.energy.negativeElectricJ>0&&p.energy.slipM>0&&p.energy.slipJ>0);
  const paused=await send({paused:true});
  assert.deepEqual(p.energy,paused.energy);
  return p.energy;
}
const a=await native(60);
let reference;
try{
  assert.equal((await a.send({reset:true,challenge:'off'})).energy,undefined);
  reference=await run(a);
  const slippery=await run(a,.25);
  assert.notEqual(slippery.slipM,reference.slipM);
  assert.deepEqual(await run(a),reference);
}finally{await a.close()}
const b=await wasm(60,process.argv[2]);
try{
  assert.equal((await b.send({reset:true,challenge:'off'})).energy,undefined);
  const actual=await run(b);
  for(const k of Object.keys(reference))close(actual[k],reference[k],1e-6);
  console.log('Matched native and WASM',reference);
}finally{await b.close()}
