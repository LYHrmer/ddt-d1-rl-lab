// Deterministic local policy and hand-off tests, without a map oracle.
import assert from 'node:assert/strict';
import {DepthPilot,localMean} from './nav_ppo.js';
import {DensityPilot} from './nav_density.js';
import {RearScan} from './nav_rear.js';
import {MotionPilot,PeoplePilot} from './nav_motion.js';
import {makePlanner} from './nav_planner.js';
import {PointNavigator} from './nav_control.js';
const stop={speed:0,vy:0,yaw_rate:0},cruise={...stop,speed:.8};
{
  const rear=new RearScan(),back={...stop,speed:-.35},r={x:0,y:0,yaw:0};
  const move=()=>rear.constrain(r,back,1,.62,.8).speed;
  const scan=(t,z,x=0)=>rear.update({...r,t,rearDepthTime:t,rearDepthPose:[x,0,0],
    rearDepth:Array(33).fill(3).fill(z,16,17)});
  assert.equal(move(),0);
  scan(0,3);assert.equal(move(),back.speed);
  scan(.1,1.25);assert.equal(move(),back.speed);
  scan(.2,1.15,-.10);assert.equal(move(),back.speed); // Same stationary surface.
  scan(.3,.90);assert.ok(Math.abs(move())<1e-6);
  rear.update({...r,t:.7,rearDepthTime:.3,rearDepthPose:[0,0,0],rearDepth:Array(33).fill(3)});
  assert.equal(move(),0);assert.equal(rear.points.length,0);
  scan(0,3);assert.equal(move(),back.speed);
}
{
  const rail={x:2.5,y:0,z:.025,hx:.02,hy:.82,hz:.025,kind:'hurdle'};
  function select(boxes,pose={},permit=true){
    const nav=new PointNavigator(makePlanner(boxes));
    nav.select({...frame(),speed:0,pitch:0,...pose},{x:4.8,y:0},permit);
    return nav.jumping;
  }
  assert.ok(select([rail]));
  assert.ok(!select([rail],{},false)&&!select([rail],{yaw:3}));
  assert.ok(!select([rail],{navDepth:null})&&!select([rail],{t:.4}));
  for(const variant of [{kind:'temporary'},{hz:.04,z:.04},{hx:.05}])
    assert.ok(!select([{...rail,...variant}]));
  assert.ok(!select([rail,{...rail,kind:'pillar',x:3.4}]));
}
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

const people=new PeoplePilot(),map=makePlanner([]);
const sample=(t,z)=>({...frame(),t,navDepthTime:t,navDepth:Array(13).fill(z),
  get movers(){throw Error('pedestrian truth leak')},
  get peopleReact(){throw Error('interaction flag leak')}});
function guarded(p,r,space=map){
  const cmd=p.step(r,0,4.8,.8,cruise);
  return p.guard(r,cmd,space);
}
assert.equal(people.observe(sample(0,4),0,4.8).length,85);
assert.ok(guarded(people,sample(0,4)).speed<=.36);
assert.deepEqual(guarded(people,sample(.1,1.4)),stop);
assert.ok(people.protecting);
assert.deepEqual(guarded(people,Object.assign(sample(.1,1.4),{t:.16})),stop);
assert.deepEqual(guarded(people,Object.assign(sample(.2,1),{navDepth:null})),stop);
assert.ok(people.blind);
// A mapped return cannot trigger the sudden-appearance guard.
const wall=new PeoplePilot();
guarded(wall,sample(0,4));
guarded(wall,sample(.1,1.4),{clearance:()=>0});
assert.ok(!wall.protecting);
const tight=new PeoplePilot();
tight.freedom=0;
assert.equal(guarded(tight,sample(0,1.3)).vy,0);
assert.ok(guarded(tight,sample(.1,1)).speed<0);
tight.blockedBehind=true;
assert.deepEqual(guarded(tight,sample(.2,.9)),stop);
assert.ok(guarded(tight,sample(0,4)).speed>=0);
assert.ok(!tight.protecting);
console.log('PASS crowd observation, sudden crossing, mapped returns, retreat and rear map check');

const densityPilot=new DensityPilot(map);
const clearScan=densityPilot.observe(sample(0,4),0,4.8);
assert.equal(clearScan.length,91);
assert.deepEqual(clearScan.slice(-6),[0,0,0,0,0,0]);
const occupied=densityPilot.observe(sample(.1,1.35),0,4.8);
assert.equal(occupied.length,91);
assert.ok(densityPilot.density>.99&&densityPilot.risk>.8);
assert.deepEqual(densityPilot.observe(Object.assign(sample(.1,1.35),{t:.16}),0,4.8).slice(-6),
  occupied.slice(-6),'command ticks must not decay or remeasure a camera frame');
const decay=densityPilot.observe(sample(.2,4),0,4.8).slice(-6);
assert.ok(decay[0]===0&&decay[1]>0&&decay[1]<1&&decay[3]===0&&decay[4]>0);
assert.deepEqual(densityPilot.observe(sample(0,4),0,4.8),clearScan);
const mapped=new DensityPilot({clearance:()=>0});
assert.deepEqual(mapped.observe(sample(.2,1),0,4.8).slice(-6),[0,0,0,0,0,0]);
assert.deepEqual(cmd(densityPilot,{...frame(8),navDepthTime:-1}),stop);
assert.equal(densityPilot.guard,undefined);
nav.localMode='density';
assert.ok(nav.select(r,{x:6,y:0})&&nav.local instanceof DensityPilot&&nav.crowd);
const waiting=new PointNavigator(map,'astar','density');
assert.ok(waiting.select(sample(0,4),{x:4.8,y:0}));
waiting.step(sample(0,4));
waiting.step(sample(5.1,4));
assert.equal(waiting.state,'stalled','waiting cannot extend the stall timeout');
const recovering=new PointNavigator(map,'astar','density');
assert.ok(recovering.select(sample(0,4),{x:4.8,y:0}));
recovering.step(sample(0,4));
recovering.step(Object.assign(sample(3,4),{x:-.4,speed:-.2}));
recovering.step(Object.assign(sample(4.5,4),{x:-.3,speed:.2}));
recovering.step(Object.assign(sample(5.1,4),{x:-.2,speed:.2}));
assert.ok(recovering.active&&recovering.recoveryUsed);
recovering.step(Object.assign(sample(9.6,4),{x:-.2,speed:0}));
assert.equal(recovering.state,'stalled','only one recovery per waypoint');
nav.localMode='motion';
nav.cancel();
assert.ok(!nav.crowd&&nav.local.constructor===MotionPilot);
console.log('PASS density pressure, map masking, hold, recovery and controller isolation');
