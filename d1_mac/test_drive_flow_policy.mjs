// node d1_mac/test_drive_flow_policy.mjs SITE
// Feed the release actors identical sensor histories, without loading MuJoCo.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]??'.mac-cache/site');
const local=name=>import(pathToFileURL(resolve(dir,name)).href);
const {Flow}=await local('flow_policy.js');
const {approach}=await local('flow_approach.js');
const {Range}=await local('range_policy.js');
const {quad,traction,relay,stride,tempo,support,range,flow}=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const prior=[quad,traction,relay,stride,tempo,support,range];
const current=new Flow(...prior,flow);
const previous=new Range(...prior);
assert.throws(()=>new Flow(...prior,null),/Missing Flow/);

function frame(q,cmd,pitch,edge,speed=.55){
  q.force=[180,140,80,60];
  q.map.age=0;
  // Left and right camera strips, in odometry coordinates, with a split edge.
  const origin=q.map.travel+.01*(q.map.v+speed);
  const c=Math.cos(pitch),s=Math.sin(pitch);
  for(let j=-12;j<=24;j++){
    const k=Math.round(origin/.04)+j;
    const high=k*.04-origin>=edge;
    q.map.z[0].set(k,high?.085:0);
    q.map.z[1].set(k,high?.035:0);
  }
  const out=q.step(null,[c,0,s,0,1,0,-s,0,c],[0,0,.3],speed,cmd,
                   {steer:0,delta:Array(6).fill(0)},[.55,0]);
  assert.ok(Math.abs(out.steer)<=5 && out.delta.every(v=>Math.abs(v)<=5));
  assert.ok(out.legs.every((v,j)=>Math.abs(v)<=(j%3===2?.4:.25)));
  return out;
}

for(const cmd of [.52,.58,.6075,.6175,.6325,.68]){
  current.reset();
  previous.reset();
  for(let t=0;t<240;t++){
    const edge=.51-(t%80)*.011,pitch=.17*Math.sin(t*.13);
    assert.deepEqual(frame(current,cmd,pitch,edge),frame(previous,cmd,pitch,edge));
    assert.equal(current.activity,0);
  }
}
for(const [name,pitch,edge,speed] of [['reach',.15,.18,.50],['rebound',-.13,-.20,.30]]){
  current.reset();
  previous.reset();
  let reacted=false;
  for(let t=0;t<150;t++){
    const cmd=t<10?.68:.52;
    const a=frame(current,cmd,pitch,edge,speed),b=frame(previous,cmd,pitch,edge,speed);
    if(current[name]>.05 && a.steer!==b.steer)reacted=true;
    if(t<10)assert.deepEqual(a,b);
  }
  assert.ok(reacted,name+' did not affect the action');
  current.reset();
  assert.deepEqual([current.reach,current.rebound,current.transferMemory,current.activity],[0,0,0,0]);
}
// A diagonal leg swing matters only in combination with pitch, overspeed and yaw rate.
function diagonal({yaw=1,pitch=.16,excess=.25,handover=0,both=true}={}){
  current.reset();
  current.flex=[.4,0,0,both?.4:0];
  current.handover=handover;
  const c=Math.cos(pitch),s=Math.sin(pitch);
  const out={steer:0,delta:Array(6).fill(0),legs:Array(12).fill(0)};
  approach(current,out,[c,0,s,0,1,0,-s,0,c],[0,0,yaw],.6+excess,.6,flow.parameters.approach);
  return current.catch;
}
for(const input of [{yaw:.2},{pitch:.03},{excess:0},{both:false},{handover:1}]){
  assert.equal(diagonal(input),0);
}
assert.equal(diagonal(),1);
assert.equal(diagonal({handover:.6}),.4);
current.reset();
assert.deepEqual(current.correctionKnee,[0,0,0,0]);
assert.deepEqual(current.swing,[0,0]);
console.log('PASS motion history, diagonal correction, forward recovery, limits, reset');
