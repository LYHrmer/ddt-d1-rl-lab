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
  for(const id of ['quad_48131','quad_48108','quad_48131_slow','quad_50123','quad_52101','quad_52124',
                   'quad_52101_058','quad_52101_062','quad_54122_split','quad_54123_split','quad_54123_cross',
                   'quad_52101_6075','quad_52101_6175','quad_52101_6325','quad_56123_split'])assert.ok(courses.some(c=>c.id===id));
}finally{globalThis.fetch=fetchAsset}


// A disabled load sensor must not leak into the rear fold correction.
// Feed identical synthetic split heights and commands with opposite loads.
{
  const {Flow}=await import(pathToFileURL(resolve(dir,'flow_policy.js')).href);
  const {quad,traction,relay,stride,tempo,support,range,flow}=JSON.parse(readFileSync(resolve(dir,'controller.json')));
  const actors=[0,1].map(()=>new Flow(quad,traction,relay,stride,tempo,support,range,flow,false));
  const rot=[1,0,0,0,1,0,0,0,1];
  let exercised=false;
  for(let t=0;t<220;t++){
    const frames=actors.map((q,i)=>{
      q.force=i?[180,180,0,0]:[0,0,180,180];
      q.map.age=0;
      for(let j=-10;j<=12;j++){
        const key=Math.round(q.map.travel/.04)+j;
        q.map.z[0].set(key,key%13>5?.06:0);
        q.map.z[1].set(key,key%13>6?.018:0);
      }
      const action={steer:0,delta:[0,0,0,0,0,0]};
      const frame=q.step(null,rot,[0,0,0],.6,t<100?.52:.68,action,[.6,0]);
      if(q.handover*q.gate[1]*q.low[3]*q.flex[3]>0)exercised=true;
      return frame;
    });
    assert.deepEqual(frames[0].legs,frames[1].legs);
    assert.deepEqual(frames[0].delta,frames[1].delta);
  }
  assert.ok(exercised,'Missing low-side rear swing during a speed change');
}

let now=0;
const request=(ms,options={})=>{
  now+=ms;
  return drive({course:'quad_48131',speed:.68,...options});
};
const snapshot=r=>[r.status,r.target,r.x,r.y,r.speed,r.pitch,r.roll,r.yaw,r.quad.peakPitch,r.quad.lift,r.quad.force,r.quad.assist];

async function run({course,speed,alternate,times,until=times.at(-1)+200},intervals,reference){
  const samples=new Map();
  const ready=await request(20,{course,speed,reset:true});
  assert.deepEqual([ready.t,ready.status,ready.target],[0,'ready',0]);
  assert.ok(ready.quad.force.every(v=>v>90&&v<150));
  let peak=Math.abs(ready.pitch);
  assert.equal(ready.quad.peakPitch,peak);
  let elapsed=0;
  for(let i=0;elapsed<until;i++){
    const ms=Math.min(intervals[i%intervals.length],until-elapsed);
    elapsed+=ms;
    const packet=await request(ms,{course,speed});
    // The packet at exactly 3 s reports the tick that began at 2.98 s.
    // The next tick should execute the new target even in a multi-tick frame.
    assert.equal(packet.status,'driving');
    assert.equal(Math.round(packet.t*1000),elapsed);
    const changes=times.filter(ms=>elapsed>ms).length;
    assert.equal(packet.target,changes%2 ? alternate : speed);
    if(!reference){
      peak=Math.max(peak,Math.abs(packet.pitch));
      assert.equal(packet.quad.peakPitch,peak);
    }
    const state=snapshot(packet);
    if(reference)assert.deepEqual(state,reference.get(elapsed),course+' diverged at '+elapsed+' ms');
    samples.set(elapsed,state);
  }
  return samples;
}

const originalNow=Object.getOwnPropertyDescriptor(performance,'now');
Object.defineProperty(performance,'now',{value:()=>now,configurable:true});
try{
  const split=[3000,6000,9000,12000],shift=[2620,5900,9040,11920,16200,20700,26540];
  for(const plan of [
    {course:'quad_48131',speed:.68,alternate:.52,times:split},
    {course:'quad_48131_slow',speed:.52,alternate:.68,times:split},
    {course:'quad_50123',speed:.67,alternate:.54,times:[2760,6260,8840,12160,15800,20300,26100]},
    {course:'quad_52124',speed:.66,alternate:.53,times:[2440,5780,9180,11720]},
    {course:'quad_52101',speed:.60,times:[],until:12000},
    {course:'quad_52101_058',speed:.58,times:[],until:9000},
    {course:'quad_52101_062',speed:.62,times:[],until:9000},
    {course:'quad_52101_6075',speed:.6075,times:[],until:9000},
    {course:'quad_52101_6175',speed:.6175,times:[],until:9000},
    {course:'quad_52101_6325',speed:.6325,times:[],until:9000},
    {course:'quad_56123_split',speed:.64,alternate:.55,times:[2560,5740,9120,11700]},
    {course:'quad_54122_split',speed:.65,alternate:.54,times:shift.slice(0,4)},
    {course:'quad_54123_split',speed:.65,alternate:.54,times:shift.slice(0,4)},
    {course:'quad_54123_cross',speed:.54,alternate:.65,times:shift}
  ]){
    const steady=await run(plan,[20]);
    await run(plan,[60,20,20],steady);
  }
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
