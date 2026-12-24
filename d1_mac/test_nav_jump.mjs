// node d1_mac/test_nav_jump.mjs SITE [--native] [--trace]
// Replay the actual page's global selection, sensor allowlist and held commands.
import assert from 'node:assert/strict';
import {native,wasm} from './nav_test_bridge.mjs';
import {PointNavigator} from './nav_control.js';
import {makePlanner,floorBounds} from './nav_planner.js';
const engine=process.argv.includes('--native')?'native':'wasm',challenge='jump';
const goal={x:4.8,y:0};
function observe({x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose,jumpPhase}){
  return {x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose,jumpPhase};
}
for(const dt of [20,40,60,80]){
  const sim=await (engine==='native'?native(dt):wasm(dt,process.argv[2]));
  try{
    for(const jump of [true,false]){
      let packet=await sim.send({challenge,reset:true});
      const planner=makePlanner(packet.boxes,floorBounds(packet),packet.surfaces);
      const nav=new PointNavigator(planner,'astar','ppo');
      let r=observe(packet);
      assert.ok(nav.select(r,goal,jump));
      assert.equal(nav.jumping,jump);
      const path=nav.path,trace=[],stages=new Set();
      let peakPitch=0,air=false;
      while(nav.active&&r.t<35){
        stages.add(r.jumpPhase);
        peakPitch=Math.max(peakPitch,Math.abs(r.pitch));
        air ||= packet.airborne&&r.jumpPhase==='tuck'&&Math.abs(r.x-2.5)<.23;
        const cmd=nav.step(r);
        trace.push({...r,cmd});
        if(!nav.active)break;
        packet=await sim.send({challenge,...cmd});
        r=observe(packet);
      }
      const error=Math.hypot(goal.x-r.x,goal.y-r.y);
      console.log(JSON.stringify({engine,dt,jump,seconds:+r.t.toFixed(3),state:nav.state,status:r.status,
        error:+error.toFixed(4),peakPitch:+peakPitch.toFixed(3),air,phases:[...stages],
        ...(process.argv.includes('--trace')?{path,trace}:{})}));
      assert.equal(nav.state,'arrived');
      assert.ok(error<=.15&&Math.hypot(r.speed,r.lateral_speed)<.045);
      assert.equal(air,jump);
      assert.equal(stages.has('done'),jump);
      assert.ok(!stages.has('aborted'));
    }
    // A brake during precompression must disarm the impending push.
    let r=await sim.send({challenge,reset:true});
    while(r.t<3&&r.jumpPhase!=='crouch')r=await sim.send({challenge,jump:true,speed:.8});
    assert.equal(r.jumpPhase,'crouch');
    r=await sim.send({challenge,stop:true});
    assert.equal(r.jumpPhase,'aborted');
    r=await sim.send({challenge,jump:true,speed:.8});
    assert.equal(r.jumpPhase,'aborted');
  }finally{await sim.close()}
}
