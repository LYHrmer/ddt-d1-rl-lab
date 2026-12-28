// test_jump_terrain.py extends test_support_terrain to include paced off-road routes.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {endianness} from 'node:os';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {policy,configure,auditDriver} from './test_sense_driver.mjs';

assert.equal(endianness(),'LE');
const specs=JSON.parse(readFileSync(0,'utf8'));
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
async function build(dir){
  const local=file=>import(pathToFileURL(resolve(dir,file)).href);
  const {Navigator,scheduledSpeed}=await local('drive_adapter.js');
  const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
  const params=JSON.parse(readFileSync(resolve(dir,'controller.json'),'utf8'));
  // The browser reserves the experimental load predictor for the slow stair trial.
  if(policy)Object.assign(params,configure(params));
  else{
    delete params.gripJoint;delete params.gripWide;
    delete params.gripLoad;
    delete params.gripAdaptive;
  }
  const routes=new Map(params.courses.filter(c=>c.id!=='flat'&&c.id!=='nav'&&c.id!=='nav_hub').map(r=>[r.id,r]));
  assert.deepEqual([...routes.keys()].sort(),specs.map(s=>s.name).sort());
  return {Navigator,scheduledSpeed,Physics,makeXML,params,routes,M:await loadMuJoCo('./mujoco')};
}

function run(env,route,spec){
  const {M,Navigator,scheduledSpeed,Physics,makeXML,params}=env;
  const fusion=route.id.startsWith('fusion'),slalom=route.id==='slalom';
  const quad=route.id.startsWith('quad_');
  const nav=new Navigator(params,quad?'flow':fusion?'fusion':slalom);
  const sim=new Physics(M,makeXML(xml,route),fusion?34:20,quad?'quad':slalom||fusion);
  try{
    const digest=createHash('sha256'),xs=[],deg=180/Math.PI;
    let terminal='timeout',pitch=0,roll=0,lateral=0;
    // Same settling, speed and command cycle as drive(). Skip visual meshes only.
    sim.state=()=>null;
    for(let i=0;i<10;i++)nav.step(sim);
    for(let tick=0;tick<=spec.ticks;tick++){
      if(tick)nav.step(sim,{speed:scheduledSpeed(route.id,tick-1,spec.speed)});
      for(const field of ['qpos','qvel','ctrl']){
        const v=sim.d[field];
        assert.ok(v instanceof Float64Array);
        digest.update(v);
      }
      const x=sim.d.qpos[0],y=sim.d.qpos[1];
      xs.push(x);
      pitch=Math.max(pitch,Math.abs(sim.pitch)*deg);
      roll=Math.max(roll,Math.abs(sim.roll)*deg);
      lateral=Math.max(lateral,Math.abs(y));
      if(sim.obstacleHit)terminal='collision';
      else if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9))terminal='fallen';
      else if(x< -2.4||Math.abs(y)>route.width/2-.32)terminal='boundary';
      else if(x>=spec.goal)terminal='finish';
      else if(tick>=125&&x-xs[tick-125]<.04)terminal='stall';
      if(terminal!=='timeout')break;
    }
    return {terminal,time_s:(xs.length-1)*.02,x:xs.at(-1),max_y_m:lateral,
            roll_deg:roll,pitch_deg:pitch,trajectory_sha256:digest.digest('hex'),
            ...(policy?auditDriver(nav):{})};
  } finally {sim.dispose()}
}


const env=await build(process.argv[2]);
const [part,total]=(process.argv.slice(3).find(x=>!x.startsWith('--'))??'0/1').split('/').map(Number);
assert.ok(Number.isInteger(part)&&Number.isInteger(total)&&part>=0&&part<total);
const records=specs.filter((_,i)=>i%total===part).map(spec=>{
  const route=env.routes.get(spec.name);
  assert.equal(spec.goal,route.goal??(spec.name==='slalom'?6.2:route.profile.at(-2)[0]+.70));
  return run(env,route,spec);
});
console.log(JSON.stringify(records));
