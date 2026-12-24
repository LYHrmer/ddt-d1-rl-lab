// Run with Node 22.18+ from the repository root after building the static site.
// Tests the files in the publication directory, including its bundled WASM.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]||'.mac-cache/site');
const asset=name=>readFileSync(resolve(dir,name),'utf8');
const local=name=>import(pathToFileURL(resolve(dir,name)).href);
const {loadMuJoCo,makeXML,Physics}=await local('drive_wasm.js');
const {Pilot}=await local('drive_policy.js');
const {Navigator,scheduledSpeed}=await local('drive_adapter.js');
const {DX,axle}=await local('quad_policy.js');
const {Traction}=await local('traction_policy.js');
const {courses,...weights}=JSON.parse(asset('controller.json'));
assert.equal(new Set(courses.map(c=>c.id)).size,42);
assert.ok(asset('index.html').includes('"wasm":true'));
// The first command acts at t=0 after settling. Verify both sides of each
// transition, and that changing the slider, braking or turning always wins.
const shiftTicks=[2.62,5.90,9.04,11.92,16.2,20.7,26.54].map(t=>Math.ceil(t/.02));
const splitTicks=[150,300,450,600,800,1050,1350];
for(const [id,start,alternate,ticks] of [
  ['quad_48131',.68,.52,splitTicks],
  ['quad_48131_slow',.52,.68,splitTicks],
  ['quad_50123',.67,.54,[138,313,442,608,790,1015,1305]],
  ['quad_52124',.66,.53,[122,289,459,586,823,1026,1343]],
  ['quad_56123_split',.64,.55,[2.56,5.74,9.12,11.70,16.04,20.76,26.84].map(t=>Math.ceil(t/.02))],
  ['quad_54122_split',.65,.54,shiftTicks],
  ['quad_54123_split',.65,.54,shiftTicks],
  ['quad_54123_cross',.54,.65,shiftTicks]
]){
  assert.ok(courses.some(r=>r.id===id));
  assert.equal(scheduledSpeed(id,0,start),start);
  for(const [i,tick] of ticks.entries()){
    assert.equal(scheduledSpeed(id,tick-1,start),i%2 ? alternate : start);
    assert.equal(scheduledSpeed(id,tick,start),i%2 ? start : alternate);
  }
  for(const speed of [0,-.38,.60,.58,.62,.64,.55,.65,.66,.53,.67,.68,.52,.54,.69,.80]){
    if(speed!==start)assert.equal(scheduledSpeed(id,200,speed),speed);
  }
  assert.equal(scheduledSpeed(id,200,start,.18),start);
  assert.equal(scheduledSpeed(id,200,start,0,-.45),start);
}
assert.deepEqual(courses.find(r=>r.id==='quad_48131_slow').pieces,
                 courses.find(r=>r.id==='quad_48131').pieces);
assert.equal(scheduledSpeed('quad_48108',200,.68),.68);
for(const [id,v] of [['quad_52101_058',.58],['quad_52101',.60],['quad_52101_062',.62],
                     ['quad_52101_6075',.6075],['quad_52101_6175',.6175],['quad_52101_6325',.6325]]){
  assert.deepEqual(courses.find(r=>r.id===id).pieces,courses.find(r=>r.id==='quad_52101').pieces);
  for(const tick of shiftTicks)assert.equal(scheduledSpeed(id,tick,v),v);
}
assert.equal(scheduledSpeed('quad_43202',200,.68),.68);

const M=await loadMuJoCo('./mujoco');
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');

// A front-left contact may change only the later rear-left preview at the
// same odometry position. Neither an unloaded wheel nor stale vision suffices.
function frontReading(load=180,feedback=true){
  const actor=new Traction(weights.quad,weights.traction,feedback);
  actor.map.z[0].set(Math.round(axle[0]/DX),.01);
  actor.force=[load,100,90,80];
  actor.hubs=[.04,0,0,0];
  actor.sense();
  return actor;
}
function rearCommand(actor){
  actor.force.fill(0);
  actor.map.travel=axle[0]-axle[2];
  const action={delta:Array(6).fill(0),steer:0};
  return actor.step(null,[1,0,0,0,1,0,0,0,1],[0,0,0],0,.6,action,[0,0]).legs;
}
const active=frontReading(),disabled=frontReading(180,false);
assert.ok(active.memory[0].size&&!active.memory[1].size);
active.surface(true,0,axle[2],.16);
assert.deepEqual(active.correction,[0,0]);
const actual=rearCommand(active),without=rearCommand(disabled);
assert.ok(actual[8]<without[8]);
for(const i of [0,1,3])assert.deepEqual(actual.slice(i*3,i*3+3),without.slice(i*3,i*3+3));
assert.ok(active.correction[0]>0&&active.correction[0]<=.016);
assert.equal(active.correction[1],0);
assert.deepEqual(disabled.correction,[0,0]);
assert.equal(frontReading(20).memory[0].size,0);
active.map.age=16;
rearCommand(active);
assert.ok(active.memory.every(row=>!row.size));

function run(sim,speed,ticks,turn=0,blind=false) {
  sim.reset();
  const actor=new Pilot(weights);
  let state,front=false,rear=false;
  for(let i=0;i<ticks+10;i++){
    const cmd=i<10?0:speed;
    const obs=sim.observe(Math.max(0,cmd));
    if(blind)obs.depth=null;
    const action=actor.act(obs,cmd,i<10?0:turn);
    state=sim.step(action);
    front ||= action.delta[1]<-.05;
    rear ||= action.delta[4]<-.05;
    assert.ok(Number.isFinite(state.x) && Math.abs(state.pitch)<.9);
  }
  assert.equal(actor.grid.length,2560);
  return {...state,front,rear,mapped:actor.grid.some(Number.isFinite)};
}

for(const route of courses) {
  const quad=route.id.startsWith('quad_');
  const sim=new Physics(M,makeXML(xml,route),route.id==='flat'||route.id.startsWith('fusion')?34:20,
                        quad?'quad':undefined);
  try {
    const smoke=run(sim,0,5);
    assert.ok(smoke.mapped && !smoke.front && !smoke.rear);
    if(quad){
      const rocks=route.pieces.filter(p=>p.dynamic);
      assert.equal(sim.rays.length,40*120);
      assert.equal(sim.m.nq,23+rocks.length*7);
      assert.equal(sim.m.nv,22+rocks.length*6);
      assert.equal(smoke.rocks.length,rocks.length);
      assert.ok(sim.wheelFeedback().force.every(n=>Number.isFinite(n)&&n>=0));
      if(['quad_44112','quad_43202','quad_48108','quad_50123','quad_52101','quad_52101_058','quad_52101_062',
          'quad_52101_6075','quad_52101_6175','quad_52101_6325','quad_54123_cross'].includes(route.id))assert.equal(rocks.length,6);
      if(['quad_43202_slow','quad_44111','quad_48131','quad_48131_slow','quad_52124','quad_54122_split','quad_54123_split','quad_56123_split'].includes(route.id))assert.equal(rocks.length,0);
      assert.equal(sim.geometry.filter(g=>g.name==='floor').length,1);
      if(route.id==='quad_split'){
        sim.reset();
        const nav=new Navigator(weights,'flow');
        for(let i=0;i<10;i++)nav.step(sim);
        const rest=sim.wheelFeedback();
        assert.ok(rest.force.every(n=>n>90&&n<150));
        assert.ok(rest.height.every(h=>Math.abs(h)<.005));
        let independent=false;
        for(let i=0;i<155;i++){
          nav.step(sim,{speed:.60});
          const u=sim.applied;
          independent ||= Math.abs(u[2]-u[6])*.40>.06;
        }
        assert.ok(independent && nav.quad.valid.some(Boolean));
        for(let i=0;i<=16;i++)nav.quad.map.update([],sim.speed);
        assert.ok(nav.quad.map.z.every(row=>!row.size),'Reject stale depth');
        for(let i=0;i<10;i++)nav.step(sim,{speed:.60});
        assert.ok(nav.quad.map.z.some(row=>row.size));
        nav.step(sim,{speed:.6,yaw_rate:.45});
        assert.ok(nav.quad.map.z.every(row=>!row.size),'Invalidate maps on manual turn');
        assert.ok(!nav.quad.valid.some(Boolean));
      }
    }
    if(route.id.startsWith('fusion')){
      // A manual lateral or turning command interrupts camera guidance.
      // Releasing the controls must brake in the active controller.
      sim.reset();
      const nav=new Navigator(weights,'fusion');
      for(let i=0;i<10;i++)nav.step(sim);
      for(let i=0;i<95;i++)nav.step(sim,{speed:2.2});
      assert.equal(nav.stage,'avoid');
      assert.ok(nav.vx<2.2&&nav.detected);
      nav.step(sim,{speed:.8,vy:.18,yaw_rate:.45});
      assert.deepEqual([nav.avoiding,nav.vx,nav.vy,nav.yawRate],[false,.8,.18,.45]);
      nav.step(sim,{speed:2.2});
      assert.equal(nav.stage,'avoid');
      let s;
      for(let i=0;i<100;i++)s=nav.step(sim);
      assert.deepEqual([nav.vx,nav.vy,nav.yawRate],[0,0,0]);
      assert.ok(Math.hypot(s.vx,s.vy)<.05&&!sim.obstacleHit);
    }
    if(route.id==='flat') {
      const straight=run(sim,.6,115);
      assert.ok(Math.abs(straight.speed-.6)<.035 && !straight.front && !straight.rear);
      for(const direction of [-1,1])assert.ok(run(sim,0,55,direction).yaw*direction>.1);
      assert.ok(run(sim,-.38,65).x<-.18);
    }
    if(['stairs_50','stairs_60','mixed_60'].includes(route.id)){
      const goal=route.profile.at(-2)[0]+.60;
      const result=run(sim,.6,Math.ceil(50*(goal/.6+2.0)));
      assert.ok(result.x>goal && result.front && result.rear && result.mapped,route.id);
      console.log(route.id,'x',result.x.toFixed(2),'m');
    }
    if(route.id==='stairs_50'){
      const blind=run(sim,.6,180,0,true);
      assert.ok(!blind.front && !blind.rear && !blind.mapped);
    }
  } finally {sim.dispose()}
}
console.log('PASS: 42 routes, timed speed changes, steering, reverse, visual lift commands and default crossings');
