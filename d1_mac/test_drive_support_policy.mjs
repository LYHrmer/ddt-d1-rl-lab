// node d1_mac/test_drive_support_policy.mjs SITE
// Verify that the short-rise and late heading refinements leave the constant
// command audit unchanged below their gates, including strong pitch events.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]??'.mac-cache/site');
const {Support}=await import(pathToFileURL(resolve(dir,'support_policy.js')).href);
const {quad,traction,relay,stride,tempo,support}=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const base={...support,parameters:{...support.parameters,front:0,brace:0}};
const actor=(weights,feedback=true)=>new Support(quad,traction,relay,stride,tempo,weights,feedback);

function frame(q,cmd,yaw,rate,load=230){
  const pitch=.135,cp=Math.cos(pitch),sp=Math.sin(pitch),c=Math.cos(yaw),s=Math.sin(yaw);
  const rot=[c*cp,-s,c*sp,s*cp,c,s*sp,-sp,0,cp];
  q.force=[load,load,0,0];
  q.map.age=0;
  for(let j=-10;j<25;j++){
    const i=Math.round(q.map.travel/.04)+j;
    q.map.z[0].set(i,i%21>=12&&i%21<16?.064:0);
    q.map.z[1].set(i,0);
  }
  return q.step(null,rot,[0,.1,rate],.5,cmd,{steer:0,delta:[0,0,0,0,0,0]},[.5,0]);
}
for(const sign of [-1,1]){
  const q=actor(support),unmodified=actor(base);
  for(let i=0;i<300;i++){
    const angle=sign*(9.4*Math.PI/180)*Math.sin(i/48);
    assert.deepEqual(frame(q,.60,angle,sign),frame(unmodified,.60,angle,sign));
    assert.equal(q.activity,0);
  }
  assert.ok(q.risk>.5);
  assert.ok(q.balance>.72);
  assert.deepEqual(frame(q,.60,sign*.21,-sign),frame(unmodified,.60,sign*.21,-sign));
  const a=frame(q,.60,sign*.21,sign),b=frame(unmodified,.60,sign*.21,sign);
  assert.ok(sign*(a.legs[1]-b.legs[1])>0);
  assert.ok(sign*(a.legs[4]-b.legs[4])<0);
  q.reset();
  assert.equal(q.risk,0);
  assert.equal(q.balance,0);
  assert.equal(q.activity,0);
}
const noContact=actor(support,false),off=actor(support,false);
const pulse=actor(support),plain=actor(base);
let moved=false;
for(let i=0;i<180;i++){
  const speed=i<10?.54:.67;
  assert.deepEqual(frame(noContact,speed,.21,1,0),frame(off,speed,.21,1));
  const a=frame(pulse,speed,0,0),b=frame(plain,speed,0,0);
  if(a.legs[2]!==b.legs[2])moved=true;
}
assert.ok(moved,'Narrow-rise branch must affect the swing with a changing command');
console.log('PASS: constant-command equivalence, short-rise preview, axle feedback and yaw gates');
