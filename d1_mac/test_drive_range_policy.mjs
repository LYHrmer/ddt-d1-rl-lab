// node d1_mac/test_drive_range_policy.mjs SITE
// Feed the release actors identical sensor histories, without loading MuJoCo.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]??'.mac-cache/site');
const local=name=>import(pathToFileURL(resolve(dir,name)).href);
const {Support}=await local('support_policy.js');
const {Range}=await local('range_policy.js');
const {quad,traction,relay,stride,tempo,support,range}=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const prior=[quad,traction,relay,stride,tempo,support];
const current=new Range(...prior,range);
const previous=new Support(...prior);
assert.throws(()=>new Range(...prior,null),/Missing Range/);

function frame(q,cmd,pitch,edge){
  q.force=[180,140,80,60];
  q.map.age=0;
  // Left and right camera strips, in odometry coordinates, with a split edge.
  const origin=q.map.travel+.01*(q.map.v+.55);
  const c=Math.cos(pitch),s=Math.sin(pitch);
  for(let j=-12;j<=24;j++){
    const k=Math.round(origin/.04)+j;
    const high=k*.04-origin>=edge;
    q.map.z[0].set(k,high?.085:0);
    q.map.z[1].set(k,high?.035:0);
  }
  const out=q.step(null,[c,0,s,0,1,0,-s,0,c],[0,0,.3],.55,cmd,
                   {steer:0,delta:Array(6).fill(0)},[.55,0]);
  assert.ok(Math.abs(out.steer)<=5 && out.delta.every(v=>Math.abs(v)<=5));
  assert.ok(out.legs.every((v,j)=>Math.abs(v)<=(j%3===2?.4:.25)));
  return out;
}

for(const cmd of [.52,.58,.62,.68]){
  current.reset();
  previous.reset();
  for(let t=0;t<240;t++){
    const edge=.51-(t%80)*.011,pitch=.17*Math.sin(t*.13);
    assert.deepEqual(frame(current,cmd,pitch,edge),frame(previous,cmd,pitch,edge));
    assert.equal(current.activity,0);
  }
}
for(const [name,pitch,edge] of [['tilt',.17,Infinity],['settle',.15,.18],['catchup',-.13,-.20]]){
  current.reset();
  previous.reset();
  let reacted=false;
  for(let t=0;t<150;t++){
    const cmd=t<10?.68:.52;
    const a=frame(current,cmd,pitch,edge),b=frame(previous,cmd,pitch,edge);
    if(current[name]>.1 && a.steer!==b.steer)reacted=true;
    if(t<10)assert.deepEqual(a,b);
  }
  assert.ok(reacted,name+' branch did not adjust the action');
  current.reset();
  assert.deepEqual([current.settle,current.catchup,current.tilt,current.activity],[0,0,0,0]);
}
console.log('PASS constant commands, braking, axle recovery, actuator limits, reset');
