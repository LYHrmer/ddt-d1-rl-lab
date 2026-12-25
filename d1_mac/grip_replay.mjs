// Record the same 0.50 m/s nominal stairs as test_power_regression.collect_navigator.
// Run from the repo root: node d1_mac/grip_replay.mjs SITE OUTPUT_DIRECTORY
// Store the 23 actual WASM joint coordinates. The offline viewer instantiates
// the OEM geometry with drive_server.poses, without advancing native physics.
import assert from 'node:assert/strict';
import {readFileSync,mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';

const [dir,out]=process.argv.slice(2);
const local=file=>import(pathToFileURL(resolve(dir,file)).href);
const {loadMuJoCo,makeXML,Physics,EnergyMeter}=await local('drive_wasm.js');
const {Navigator}=await local('drive_adapter.js');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const M=await loadMuJoCo('./mujoco'),xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const route=params.courses.find(c=>c.id==='stairs_80');
const {profile,width,goal}=route;
const edges=profile.flatMap(([x,top],i)=>{
  const prev=profile[i-1];
  return prev&&prev[0]===x&&top>prev[1]?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
});
assert.equal(edges.length,4);
const enter=edges[0].x-.5, exit=edges.at(-1).x+.6, command=.5;

function record(weights){
  const wrapped=Object.create(M),force=new M.DoubleBuffer(6);
  const nav=new Navigator(weights),sim=new Physics(wrapped,makeXML(xml,route));
  try {
    const {events,track,setDelta}=audit(M,sim,edges,force);
    wrapped.mj_step=(m,d)=>{
      M.mj_step(m,d);
      const u=sim.applied;
      assert.equal(u[2],u[6]);
      assert.equal(u[10],u[14]);
      setDelta([0,.4*u[2],0,0,.4*u[10],0]);
      track(m,d);
    };
    for(let i=0;i<10;i++)nav.step(sim);
    sim.workJ=0;
    sim.energy=new EnergyMeter(sim);
    const frames=[];
    function pose(){
      const rad=180/Math.PI, qpos=Array.from(sim.d.qpos),[x,y,z]=qpos;
      frames.push({qpos,t:frames.length*.02,x,y,z,pitch:sim.pitch*rad,roll:sim.roll*rad,
        yaw:sim.yaw*rad,speed:sim.speed,force:sim.wheelFeedback().force,energy:sim.energy.snapshot(),
        risk:nav.grip.risk,confidence:nav.grip.confidence,frontShare:nav.grip.frontShare,
        lifts:events.filter(row=>row.every(e=>e.active&&e.crossed)).length});
    }
    pose();
    Object.assign(frames[0],{course:route.id,profile,width,goal,boxes:[]});
    let entry=null,finish=null,status='timeout';
    for(let i=0;i<Math.ceil((exit/command+3)*50);i++){
      const x=sim.d.qpos[0],s=nav.step(sim,{speed:command});
      pose();
      const at=p=>s.time-.02*(s.x-p)/(s.x-x);
      if(entry===null&&s.x>=enter)entry=at(enter);
      if(Math.cos(s.pitch)*Math.cos(s.roll)<Math.cos(.9)){status='fallen';break}
      if(s.x>=exit){finish=at(exit);status='finish';break}
    }
    frames.at(-1).status=status;
    const success=finish!==null&&events.flat().every(e=>e.crossed);
    const stages=events.map(row=>row.every(e=>e.active&&e.crossed));
    const actual=success?(exit-enter)/(finish-entry):null;
    return {engine:'wasm',domain:{},command,index:'网页标称',success,actual,stages,frames};
  } finally {sim.dispose();force.delete()}
}

mkdirSync(out,{recursive:true});
assert.ok(params.gripLoad?.loadControl.some(Boolean),'Build the site with trained web parameters first');
for(const [name,weights] of [['old',{...params,gripLoad:undefined}],['new',params]]){
  const data=record(weights);
  const {success,actual,stages,frames}=data;
  const pitch=Math.max(...frames.map(f=>Math.abs(f.pitch)));
  console.log(name,{success,actual,stages,pitch});
  if(name==='old'){
    assert.ok(success&&Math.abs(pitch-20.97)<.01);
    assert.equal(stages.filter(Boolean).length,1);
    assert.equal(frames.at(-1).frontShare,undefined);
  }else assert.ok(frames.every(f=>Number.isFinite(f.frontShare)));
  writeFileSync(resolve(out,name+'.json'),JSON.stringify(data)+'\n');
}
