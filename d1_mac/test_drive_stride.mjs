// node d1_mac/test_drive_stride.mjs SITE
// Drive the published WASM adapter end to end. Only the asset source and
// browser clock are local substitutes. Physics, control and UI packets are real.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]||'.mac-cache/site');
const {drive,config}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')).href);
const fetchAsset=globalThis.fetch;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(readFileSync(resolve(dir,'controller.json')));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected asset '+url);
  };
  const {courses,dt}=await config();
  assert.equal(dt,.02);
  for(const id of ['quad_48131','quad_48108'])assert.ok(courses.some(c=>c.id===id));
}finally{globalThis.fetch=fetchAsset}

let now=0;
const request=(ms,options={})=>{
  now+=ms;
  return drive({course:'quad_48131',speed:.68,...options});
};
const snapshot=r=>[r.status,r.target,r.x,r.y,r.speed,r.pitch,r.roll,r.yaw,r.quad.lift,r.quad.force,r.quad.assist];

async function run(intervals,reference){
  const samples=new Map();
  const ready=await request(20,{reset:true});
  assert.deepEqual([ready.t,ready.status,ready.target],[0,'ready',0]);
  let elapsed=0,packet;
  for(let i=0;elapsed<12500;i++){
    const ms=intervals[i%intervals.length];
    elapsed+=ms;
    packet=await request(ms);
    // The packet at exactly 3 s reports the tick that began at 2.98 s.
    // The next tick should execute the new target even in a multi-tick frame.
    assert.equal(packet.status,'driving');
    assert.equal(Math.round(packet.t*1000),elapsed);
    const changes=[3,6,9,12].filter(s=>packet.t>s).length;
    assert.equal(packet.target,changes%2 ? .52 : .68);
    const state=snapshot(packet);
    if(reference)assert.deepEqual(state,reference.get(elapsed),'Control diverged at '+elapsed+' ms');
    samples.set(elapsed,state);
  }
  return samples;
}

const originalNow=Object.getOwnPropertyDescriptor(performance,'now');
Object.defineProperty(performance,'now',{value:()=>now,configurable:true});
try{
  const steady=await run([20]);
  await run([60,20,20],steady);
  // Restart during the low phase, then check manual override, pause and stop.
  await request(20,{reset:true});
  let packet;
  for(let i=0;i<40;i++)packet=await request(80);
  assert.equal(packet.target,.52);
  assert.equal((await request(20,{turn:1})).target,.68);
  assert.equal((await request(20,{speed:.59})).target,.59);
  const beforePause=await request(20);
  packet=await request(80,{paused:true});
  assert.deepEqual([packet.status,packet.target,packet.t],['paused',0,beforePause.t]);
  for(let i=0;i<40;i++){
    packet=await request(20,{stop:true});
    assert.equal(packet.target,0);
    if(packet.status==='stopped')break;
  }
  assert.equal(packet.status,'stopped');
  assert.equal((await request(20,{reset:true})).t,0);
  assert.equal((await request(20)).target,.68);
  assert.equal((await request(500)).target,0,'Missing commands must brake even in automatic mode');
  // The same held input on the rock layout must not trigger a timed change.
  const other={course:'quad_48108'};
  packet=await request(20,other);
  assert.equal(packet.rocks.length,6);
  assert.equal(packet.t,0);
  for(let i=0;i<40;i++)packet=await request(80,other);
  assert.equal(packet.target,.68);
  console.log('PASS: timed WASM drive, frame-rate independence, reset, overrides, timeout and route change');
}finally{
  if(originalNow)Object.defineProperty(performance,'now',originalNow);
  else delete performance.now;
}
