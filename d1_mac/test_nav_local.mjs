// Deterministic local policy and hand-off tests, without a map oracle.
import assert from 'node:assert/strict';
import {DepthPilot,localMean} from './nav_ppo.js';
import {makePlanner} from './nav_planner.js';
import {PointNavigator} from './nav_control.js';
const stop={speed:0,vy:0,yaw_rate:0},cruise={...stop,speed:.8};
function frame(index){
  const navDepth=Array(13).fill(4);
  if(index!==undefined)navDepth.fill(1.5,index-1,index+2);
  return {x:0,y:0,yaw:0,t:0,speed:.3,lateral_speed:0,gyro_z:0,
          navDepth,navDepthTime:0,navDepthPose:[0,0,0]};
}
const drive=r=>new DepthPilot().step(r,0,5,.8,cruise);
assert.deepEqual(drive(frame()),cruise);
const left=drive(frame(7)),right=drive(frame(5));
assert.ok(left.vy<-.05&&left.yaw_rate<0&&right.vy>.05&&right.yaw_rate>0);
assert.ok(left.speed<.7&&right.speed<.7);
for(const bad of [{navDepth:null},{navDepth:[1,2]},{navDepth:Array(13).fill(NaN)},
    {t:.26},{navDepthTime:1},{navDepthPose:[0,0,NaN]},{speed:NaN}])
  assert.deepEqual(drive({...frame(6),...bad}),stop);
const mean=(r,angle=0)=>localMean(new DepthPilot().observe(r,angle,5));
assert.notDeepEqual(mean(frame(6)),mean({...frame(6),speed:.8}));
assert.notDeepEqual(mean(frame(6)),mean(frame(6),.25));
const nav=new PointNavigator(makePlanner([]),'astar','ppo');
const r=frame(6);
assert.ok(nav.select(r,{x:5,y:0}));
nav.step(r);
const previous=nav.local;
assert.equal(previous.memory.length,3);
nav.step({...r,x:.05,t:.06});
assert.equal(previous.memory.length,3,'duplicate frame');
assert.ok(nav.select(r,{x:6,y:.2}));
assert.equal(nav.local,previous);
nav.step({...frame(),t:.1,navDepthTime:.1});
assert.ok(previous.mix>0,'lost side returns');
previous.observe({...frame(),t:9,navDepthTime:9},0,5);
assert.equal(previous.memory.length,0);
nav.cancel();
assert.deepEqual(nav.step(r),stop);
assert.equal(nav.local.inferences,0);
console.log('PASS direction, speed, goal, frame validity, occlusion, live reroute and cancellation');
