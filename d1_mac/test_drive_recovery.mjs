// MuJoCo WASM worker for web_recovery.py. Geometry, world pose and contacts
// stay in the simulator/observer. The Navigator receives its usual sensors.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';

const dir=resolve(process.argv[2]||'.mac-cache/site');
const local=name=>import(pathToFileURL(resolve(dir,name)).href);
const {loadMuJoCo,makeXML,Physics}=await local('drive_wasm.js');
const {Navigator}=await local('drive_adapter.js');
export const params=JSON.parse(readFileSync(resolve(dir,'controller.json'),'utf8'));
export const layouts=JSON.parse(readFileSync(process.argv[3]||'d1_mac/results/recovery/web-input.json','utf8'));
const M=await loadMuJoCo('./mujoco'),xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const common=params.courses.find(c=>c.id==='fusion');
const checkpoints=new Map();
const fields=['last','tick','speed','v','ax','ay','obstacleHit'];
const arrays=['qpos','qvel','qacc_warmstart','ctrl','qacc'];
const take=(obj,keys)=>Object.fromEntries(keys.map(k=>[k,obj[k]]));

// Resume the identical part of a training rollout before any gated action.
// No checkpoint is used for the final paired evaluations.
function snapshot(sim,nav){
  const d=sim.d;
  return structuredClone({
    d:Object.fromEntries(arrays.map(k=>[k,Array.from(d[k])])),time:d.time,
    sim:take(sim,fields),obstacle:nav.obstacle,vector:{...nav.vector,w:null},
    nav:take(nav,['vx','vy','yawRate','detected','avoiding','stage','resetMap','front','rear']),
    pilot:{...nav.terrain,p:null,recovery:null}
  });
}
function restore(sim,nav,source){
  const c=structuredClone(source),d=sim.d;
  for(const k of arrays)d[k].set(c.d[k]);
  d.time=c.time;
  M.mj_forward(sim.m,d);
  for(const k of arrays)d[k].set(c.d[k]);
  Object.assign(sim,c.sim);
  Object.assign(nav,c.nav);
  Object.assign(nav.obstacle,c.obstacle);
  Object.assign(nav.vector,c.vector,{w:nav.vector.w});
  const p=nav.terrain,s=p.surface,g=p.grade;
  Object.assign(s,c.pilot.surface);
  Object.assign(g,c.pilot.grade,{surface:s});
  Object.assign(p,c.pilot,{p:p.p,surface:s,grade:g});
}
export function simulate(id,policy,training=false,balance=undefined){
  const layout=layouts[id],spec={...common,...layout};
  const edges=spec.profile.flatMap(([x,top],i,a)=>{
    const prev=a[i-1];
    return prev&&x===prev[0]&&top-prev[1]>.03?[{x,top,base:prev[1],name:'ground_'+(i+1)}]:[];
  });
  assert.equal(edges.length,4);
  const wrapped=Object.create(M);
  const sim=new Physics(wrapped,makeXML(xml,spec),34,true);
  const force=new M.DoubleBuffer(6);
  const nav=new Navigator({...params,recovery:policy,summit:balance},'fusion',{recover:!!policy,balance:!!balance});
  const extended=balance!==undefined;
  try{
    const {events,track,setDelta}=audit(M,sim,edges,force);
    wrapped.mj_step=(m,d)=>{M.mj_step(m,d);track(m,d)};
    // Omit visualization-only copies of every mesh pose in the headless loop.
    sim.state=function(){
      const {qpos,qvel}=this.d;
      return {x:qpos[0],y:qpos[1],vx:qvel[0],pitch:this.pitch,roll:this.roll,yaw:this.yaw};
    };
    const step=sim.step.bind(sim);
    sim.step=action=>{
      const result=step(action);
      setDelta(action.delta??[0,0,0,0,0,0]);
      return result;
    };
    if(training&&checkpoints.has(id))restore(sim,nav,checkpoints.get(id));
    else for(let i=0;i<10;i++)nav.step(sim);
    let s=sim.state(),terminal='timeout',vmin=5,first=null,yaw=null,roll=0,peak=0;
    let applied=false,adjusted=false;
    let pitch=0,squared=0,samples=0;
    const zone=edges[0].x-.50,exit=edges.at(-1).x+.60;
    const goal=spec.goal??16.35;
    const boxes=[];
    const end=training?1600:goal>20?4510:2260;
    while(sim.tick<end){
      if(training&&!checkpoints.has(id)&&s.x>=13.10){
        assert.ok(!applied&&nav.stage==='terrain');
        checkpoints.set(id,snapshot(sim,nav));
      }
      const prior=s;
      s=nav.step(sim,{speed:2.2});
      const map=nav.terrain.surface;
      applied||=!!policy&&map.faces.some(e=>e.n>=2&&e.h>.063&&e.x-map.x<1.28);
      if(extended){
        adjusted||=!!balance&&map.faces.some(e=>e.tail!=null);
        if(s.x>=zone&&s.x<=exit){
          pitch=Math.max(pitch,Math.abs(s.pitch));
          squared+=s.pitch**2;
          samples++;
        }
      }
      if(s.x>(goal>20?zone:13.8))vmin=Math.min(vmin,s.vx);
      if(nav.detected&&first===null)first=prior.vx;
      if(s.x>=spec.boxes[boxes.length]?.x)boxes.push(s.vx);
      if(s.x>=edges[0].x-.6&&yaw===null)yaw=s.yaw*180/Math.PI;
      roll=Math.max(roll,Math.abs(s.roll)*180/Math.PI);
      peak=Math.max(peak,s.vx);
      if(sim.obstacleHit)terminal='collision';
      else if(Math.cos(s.roll)*Math.cos(s.pitch)<Math.cos(.9))terminal='fallen';
      else if(s.x< -2.4||Math.abs(s.y)>spec.width/2-.32)terminal='boundary';
      else if(s.x>=goal)terminal='finish';
      if(terminal!=='timeout')break;
    }
    const count=predicate=>events.filter(row=>row.every(predicate)).length;
    const active=count(e=>e.active&&e.crossed),crossed=count(e=>e.crossed),loaded=count(e=>e.loaded);
    const ok=terminal==='finish'&&crossed===4;
    const air=events.map(row=>Math.min(...row.map(e=>e.maxAir)));
    const stats=extended?{
      pitch:samples?pitch*57.2958:null,rms:samples?Math.sqrt(squared/samples)*57.2958:null,
      adjusted,terminalSupport:events.at(-1).every(e=>e.loaded),
      lastUpwardNs:events.at(-1).reduce((sum,e)=>sum+e.upward,0),
      lastAirMs:[0,2].map(i=>Math.min(...events.at(-1).slice(i,i+2).map(e=>e.maxAir)))
    }:{};
    if(training)return {ok,active,air,min:vmin,...stats,loaded};
    return {terminal,x:s.x,time:(sim.tick-10)*.02,passed:ok,active,crossed,loaded,airMs:air,
      firstSeenMps:first,boxCenterMps:boxes,peakMps:peak,approachYawDeg:yaw,peakRollDeg:roll,
      minStairMps:vmin,highStepCorrection:applied,...stats};
  }finally{sim.dispose();force.delete()}
}
if(import.meta.url===pathToFileURL(process.argv[1]).href)for await(const line of createInterface({input:process.stdin})){
  const {ids,policy}=JSON.parse(line);
  if(policy){
    console.log(JSON.stringify(ids.map(id=>simulate(id,policy,true))));
  }else{
    const pairs=ids.map(id=>{
      const before=simulate(id,null),after=simulate(id,params.recovery);
      assert.deepEqual(before.boxCenterMps,after.boxCenterMps);
      if(!after.highStepCorrection)assert.deepEqual(after,before);
      return {id,before,after};
    });
    console.log(JSON.stringify(pairs,(_,v)=>typeof v==='number'?+v.toFixed(6):v));
  }
}
