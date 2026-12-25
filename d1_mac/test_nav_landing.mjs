// Run from the repository root with node d1_mac/test_nav_landing.mjs SITE
import assert from 'node:assert/strict';
import {LandingStats} from './drive_wasm.js';
import {native,wasm} from './nav_test_bridge.mjs';
import {makePlanner,floorBounds} from './nav_planner.js';
import {PointNavigator} from './nav_control.js';

const zero={count:0,pitchDeg:0,rollDeg:0,tiltDeg:0,settleS:0};
const tracker=new LandingStats();
function ticks(n,contact,pitch=0,roll=0){
  const d={ncon:contact,qvel:new Float64Array(6)};
  for(let i=0;i<n;i++)tracker.record({d,pitch:pitch*Math.PI/180,roll:roll*Math.PI/180});
}
tracker.arm();
ticks(49,0);ticks(1,1,10);
assert.deepEqual(tracker.totals,zero);
ticks(90,0);ticks(70,1,3,4);ticks(130,1);ticks(20,1,20,20);
assert.equal(tracker.totals.count,1);
assert.equal(tracker.totals.settleS,.14);
assert.ok(Math.abs(tracker.totals.tiltDeg-5)<1e-10);
tracker.arm();
ticks(80,0);ticks(151,1,4);ticks(49,1);
assert.equal(tracker.totals.count,2);
assert.equal(tracker.totals.settleS,.4);
assert.equal(tracker.totals.pitchDeg,4);
assert.equal(tracker.totals.rollDeg,4);
assert.ok(Math.abs(tracker.totals.tiltDeg-5)<1e-10);

const observed=[];
for(const backend of ['native','wasm']){
  const sim=backend==='native'?await native(60):await wasm(60,process.argv[2]);
  try{
    assert.equal((await sim.send({reset:true,challenge:'off'})).landing,undefined);
    const challenge='linkHub';
    const initial=await sim.send({reset:true,challenge});
    assert.deepEqual(initial.landing,zero);
    const boxes=initial.boxes.filter(b=>b.kind!=='temporary');
    const n=new PointNavigator(makePlanner(boxes,floorBounds(initial),initial.surfaces));
    n.links=boxes.filter(b=>b.kind==='hurdle');
    n.preference='fast';
    let p=initial;
    assert.ok(n.select(p,{x:15.5,y:-8}));
    while(n.active&&p.t<98){
      const cmd=n.step(p);
      if(!n.active)break;
      p=await sim.send({challenge,...cmd});
    }
    const jumps=n.trip.history.filter(e=>e.type==='clear'&&e.action==='jump');
    assert.equal(n.state,'arrived');
    assert.ok(jumps.length>0);
    assert.equal(p.landing.count,jumps.length);
    assert.ok(p.landing.pitchDeg>0&&p.landing.rollDeg>0);
    assert.ok(p.landing.tiltDeg>=Math.max(p.landing.pitchDeg,p.landing.rollDeg));
    assert.ok(p.landing.settleS>0&&p.landing.settleS<=.4);
    assert.deepEqual(initial.landing,zero);
    assert.deepEqual((await sim.send({reset:true,challenge})).landing,zero);
    observed.push(p.landing);
    console.log(backend,p.landing);
  }finally{
    await sim.close();
  }
}

for(const key of ['pitchDeg','rollDeg','tiltDeg','settleS']){
  const tolerance=key==='settleS'?.004:.025;
  assert.ok(Math.abs(observed[0][key]-observed[1][key])<=tolerance,'backend difference: '+key);
}
