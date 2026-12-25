// node d1_mac/test_jump_global.mjs SITE
// Exercise both directions with live WASM raycasts and actual MuJoCo contacts.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {Crossing} from './jump_control.js';

const site=resolve(process.argv[2]||'.mac-cache/site');
const moduleURL=f=>pathToFileURL(resolve(site,f)).href;
const {Navigator}=await import(moduleURL('drive_adapter.js'));
const {Physics,loadMuJoCo,makeXML}=await import(moduleURL('drive_wasm.js'));
const M=await loadMuJoCo('./mujoco');
const robot=readFileSync('.d1-mjcf/robot.xml','utf8');
const params=JSON.parse(readFileSync(resolve(site,'controller.json'),'utf8'));
const hub=params.courses.find(x=>x.id==='nav_hub');
const rows=JSON.parse(execFileSync(process.env.PYTHON||'.venv_mac/bin/python',
  ['-m','d1_mac.test_jump_global','--report']));
const create=boxes=>new Physics(M,makeXML(robot,{...hub,boxes,surfaces:[]}),20,'quad');
for(const {bar,skill,speed,start,over,direction,view,status} of rows){
  const sim=create([bar]);
  const actor=new Navigator(params,'nav');
  try{
    for(let j=0;j<10;j++)actor.step(sim);
    const c=actor.crossing=new Crossing(params.jumpMotor,true);
    actor.railGeom=sim.geometry.findIndex(g=>g.name==='barrier_0');
    actor.rails=[{box:bar,id:actor.railGeom}];
    sim.d.qpos.set(start);
    M.mj_forward(sim.m,sim.d);
    for(let i=0;i<300;i++){
      actor.step(sim,{speed,skill:i<21?'scan':skill});
      if(['done','aborted'].includes(c.phase)||sim.obstacleHit)break;
    }
    assert.equal(status,'done');
    assert.equal(c.phase,'done');
    assert.equal(sim.obstacleHit,false);
    assert.equal(!!c.trigger,skill==='jump');
    // The two drivers integrate odometry independently during the scan.
    // Allow one horizontal pixel at the furthest measured stand-off.
    assert.ok(Math.abs(c.view.width-view.width)<.006);
    assert.ok(Math.abs(c.view.distance-view.distance)<.01);
    assert.equal(c.view.height,view.height);
    assert.ok(Math.abs(direction*(sim.d.qpos[0]-bar.x)-over)<.01);
  }finally{sim.dispose()}
}

// Swap in an empty camera view during runup. A lost recheck must veto
// takeoff, and a held command cannot clear that decision.
const bar={x:24.5,y:-8,z:.055,hx:.02,hy:.82,hz:.055};
const sim=create([bar]),empty=create([]);
const c=new Crossing(params.jumpMotor,true);
const drive=(s,skill,...args)=>{s.tick++;return c.update(s,skill,...(args.length?args:[.5,0,0]))};
try{
  const cruise=[.6,.05,-.25];
  assert.deepEqual(drive(sim,null,...cruise),cruise);
  for(let i=0;i<2;i++){
    sim.reset(22,-8);
    for(let j=0;j<21;j++)drive(sim,'scan');
    if(!i){
      drive(sim,'detour');
      assert.equal(c.phase,'done');
      continue;
    }
    drive(sim,'jump');
    assert.equal(c.phase,'runup');
    empty.reset(23.46,-8);
    assert.deepEqual(drive(empty,'jump'),[0,0,0]);
    assert.deepEqual(drive(sim,'scan'),[0,0,0]);
    assert.equal(c.phase,'aborted');
    assert.equal(c.trigger,null);
    assert.deepEqual(drive(sim,null,...cruise),cruise);
  }
}finally{sim.dispose();empty.dispose()}
console.log('PASS',rows.length,'two-way crossings in both engines, rearming and recheck veto');
