// Deterministic local policy and hand-off tests, without a map oracle.
import assert from 'node:assert/strict';
import {DepthPilot,localMean} from './nav_ppo.js';
import {MotionPilot} from './nav_motion.js';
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

const moving=new MotionPilot();
const cmd=(pilot,r)=>pilot.step(r,0,4.8,.8,cruise);
const a=cmd(moving,frame(8)),b=cmd(new MotionPilot(),frame(4));
assert.ok(Math.abs(a.speed-b.speed)<1e-10&&Math.abs(a.vy+b.vy)<1e-10&&
  Math.abs(a.yaw_rate+b.yaw_rate)<1e-10,'mirrored approaches');
assert.deepEqual(cmd(new MotionPilot(),{...frame(8),motionKind:'traffic',motionSeed:7,
  get movers(){throw Error('truth leak')}}),a);
assert.equal(moving.observe({...frame(8),t:.06},0,4.8).length,84);
assert.equal(moving.memory.length,3);
const aged=moving.observe({...frame(),t:.51,navDepthTime:.5},0,4.8);
assert.ok(aged.slice(19,45).every(x=>x===0)&&aged.slice(45,58).some(x=>x>0));
assert.equal(moving.reflected,true);
cmd(moving,{...frame(),t:2.8,navDepthTime:2.8});
assert.equal(moving.memory.length,0);
assert.equal(moving.reflected,undefined);
cmd(moving,{...frame(4),t:3,navDepthTime:3,speed:.7});
assert.deepEqual(cmd(moving,frame(8)),a,'simulation clock reset');
for(const bad of [{t:.28},{navDepth:null},{speed:NaN},{navDepthTime:1},{gyro_z:Infinity}]){
  assert.deepEqual(cmd(moving,{...frame(8),...bad}),stop);
  assert.ok(moving.blind);
  assert.deepEqual(cmd(moving,frame(8)),a,'recover from invalid measurement');
}
assert.ok(nav.select(r,{x:5,y:0}));
nav.localMode='motion';
assert.ok(nav.select(r,{x:6,y:.2})&&nav.local instanceof MotionPilot);
const history=nav.local;
assert.ok(nav.select(r,{x:6,y:.3})&&nav.local===history);
nav.localMode='ppo';
assert.ok(nav.select(r,{x:6,y:.4})&&nav.local.constructor===DepthPilot);
console.log('PASS moving policy symmetry, input isolation, history ageing, reset and policy switching');
