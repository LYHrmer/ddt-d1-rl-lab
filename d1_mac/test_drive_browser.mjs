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
const {Navigator}=await local('drive_adapter.js');
const {courses,...weights}=JSON.parse(asset('controller.json'));
assert.equal(new Set(courses.map(c=>c.id)).size,18);
assert.ok(asset('index.html').includes('"wasm":true'));
const M=await loadMuJoCo('./mujoco');
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');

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
  const sim=new Physics(M,makeXML(xml,route),route.id==='flat'||route.id.startsWith('fusion')?34:20);
  try {
    const smoke=run(sim,0,5);
    assert.ok(smoke.mapped && !smoke.front && !smoke.rear);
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
console.log('PASS: 18 routes, steering, reverse, visual lift commands and default crossings');
