// Optional observer loaded by stride_replay via node --import. Do not copy the
// audit logic or change the controller's input, warmup or integration loop.
import {closeSync,openSync,writeSync} from 'node:fs';
import assert from 'node:assert/strict';

const fd=openSync(process.env.D1_STRIDE_RECORD,'wx');
const ticks=new Map();
globalThis.recordStrideFrame=(arm,sim,nav)=>{
  const i=ticks.get(arm)??0;
  assert.equal(sim.tick,10+i);
  ticks.set(arm,i+1);
  const {d,wheels,applied}=sim;
  const row={
    arm,i,q:Array.from(d.qpos),vx:d.qvel[0],load:sim.wheelFeedback().force,
    lift:[2,6,10,14].map(j=>-.4*applied[j]),
    wheel:[9,13,17,21].map(j=>d.qvel[j]),
    hubs:wheels.map(j=>Array.from(d.geom_xpos.subarray(3*j,3*j+3))),
    assist:Array.from(nav.quad.assist)
  };
  writeSync(fd,JSON.stringify(row)+'\n');
};
process.on('exit',()=>closeSync(fd));
