// Called by python -m d1_mac.support_terrain OLD_SITE NEW_SITE.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {endianness} from 'node:os';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

assert.equal(endianness(),'LE');
const specs=JSON.parse(readFileSync(0,'utf8'));
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
async function build(dir){
  const local=file=>import(pathToFileURL(resolve(dir,file)).href);
  const {Navigator}=await local('drive_adapter.js');
  const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
  const params=JSON.parse(readFileSync(resolve(dir,'controller.json'),'utf8'));
  const routes=new Map(params.courses.filter(c=>c.id!=='flat'&&c.id!=='nav'&&c.id!=='nav_hub'&&!c.id.startsWith('quad_')).map(r=>[r.id,r]));
  assert.deepEqual([...routes.keys()].sort(),specs.map(s=>s.name).sort());
  return {Navigator,Physics,makeXML,params,routes,M:await loadMuJoCo('./mujoco')};
}

function run(env,route,spec){
  const {M,Navigator,Physics,makeXML,params}=env;
  const fusion=route.id.startsWith('fusion'),slalom=route.id==='slalom';
  const nav=new Navigator(params,fusion?'fusion':slalom);
  assert.equal(nav.quad,null);
  const sim=new Physics(M,makeXML(xml,route),fusion?34:20,slalom||fusion);
  try{
    const digest=createHash('sha256'),xs=[],deg=180/Math.PI;
    let terminal='timeout',pitch=0,roll=0,lateral=0;
    // Same settling, speed and command cycle as drive(). Skip visual meshes only.
    sim.state=()=>null;
    for(let i=0;i<10;i++)nav.step(sim);
    for(let tick=0;tick<=spec.ticks;tick++){
      if(tick)nav.step(sim,{speed:spec.speed});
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
            roll_deg:roll,pitch_deg:pitch,trajectory_sha256:digest.digest('hex')};
  } finally {sim.dispose()}
}

const before=await build(process.argv[2]),after=await build(process.argv[3]),rows={};
if(process.argv[4]==='--flow'){
  assert.ok(before.params.range&&!before.params.flow&&after.params.flow);
  assert.deepEqual(before.params.range,after.params.range);
}else if(process.argv[4]==='--range'){
  assert.ok(before.params.support&&!before.params.range&&after.params.range);
  assert.deepEqual(before.params.support,after.params.support);
}else{
  assert.ok(before.params.tempo&&!before.params.support&&after.params.support&&!after.params.range);
  assert.deepEqual(before.params.tempo,after.params.tempo);
}
for(const spec of specs){
  const route=before.routes.get(spec.name);
  assert.deepEqual(after.routes.get(spec.name),route);
  assert.equal(spec.goal,route.goal??(spec.name==='slalom'?6.2:route.profile.at(-2)[0]+.70));
  const old=run(before,route,spec),current=run(after,route,spec);
  console.error('web',spec.name,old.terminal,current.terminal,old.trajectory_sha256===current.trajectory_sha256);
  rows[spec.name]={old,new:current};
}
console.log(JSON.stringify(rows));
