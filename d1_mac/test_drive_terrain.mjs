// Run from the repository root with Node 22+:
// node d1_mac/test_drive_terrain.mjs .mac-cache/site [drive_policy.js] [comma-separated speeds] [single route ID]
// Report only. The observer below receives ground truth, the pilot never does.
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const folder=resolve(process.argv[2]||'.mac-cache/site');
const local=name=>resolve(folder,name);
const {loadMuJoCo,makeXML,Physics}=await import(pathToFileURL(local('drive_wasm.js')).href);
const {Pilot}=await import(pathToFileURL(resolve(process.argv[3]||local('drive_policy.js'))).href);
const {courses,...weights}=JSON.parse(readFileSync(local('controller.json'),'utf8'));
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const M=await loadMuJoCo('./mujoco');
const speeds=(process.argv[4]||'.45,.50,.55,.60,.65,.70,.75,.80').split(',').map(Number);
assert.ok(speeds.every(v=>v>=.45 && v<=.80));
const measures=[];
const round=v=>Math.round(v*10000)/10000;

// Sample pre-contact flexion and loaded treads at the 2 ms physics step.
// Every wheel must have left the previous support and flexed anew.
// This is a live drive, so it has no parking score.
function audit(sim,edges,force) {
  const events=edges.map((_,r)=>sim.wheels.map(()=>({
    armed:r===0, released:r===0, flex:false, touched:false,
    air:0, active:false, crossed:false, loaded:false,
    upward:0, normal:0, edgeMM:null, maxAir:0
  })));
  const platforms=new Map(edges.map(({name},r)=>[sim.geometry.findIndex(g=>g.name===name),r]));
  const track=(m,d)=>{
    if(d.qpos[0]<edges[0].x-.7)return;
    const contacts=d.contact;
    for(let i=0;i<d.ncon;i++){
      const c=contacts.get(i);
      const r=platforms.get(c.geom1)??platforms.get(c.geom2);
      if(r!==undefined && c.efc_address>=0){
        const w=platforms.has(c.geom1)?c.geom2:c.geom1;
        const j=sim.wheels.indexOf(w);
        if(j!==-1){
          const ev=events[r][j];
          ev.touched=true;
          // MuJoCo resolves contact force in a local frame acting on geom2.
          // Integrate positive world vertical support only before axle crossing.
          if(!ev.crossed && d.geom_xpos[3*w]<edges[r].x){
            M.mj_contactForce(m,d,i,force);
            const f=force.GetView(), rot=c.frame;
            const z=(f[0]*rot[2]+f[1]*rot[5]+f[2]*rot[8])*(c.geom2===w?1:-1);
            ev.upward+=.002*Math.max(0,z);
            ev.normal+=.002*Math.max(0,f[0]);
          }
          if(!ev.loaded && Math.abs(c.frame[2])>=.7 && Math.abs(c.pos[2]-edges[r].top)<=.010 && d.geom_xpos[3*w]>=edges[r].x){
            M.mj_contactForce(m,d,i,force);
            if(force.GetView()[0]>=1){
              ev.loaded=true;
              if(r+1<events.length)events[r+1][j].armed=true;
            }
          }
        }
      }
      c.delete();
    }
    contacts.delete();
    for(let j=0;j<4;j++){
      const w=sim.wheels[j],x=d.geom_xpos[3*w],z=d.geom_xpos[3*w+2]-.087;
      const flex=-applied[j<2?1:4]>.05;
      for(let r=0;r<edges.length;r++){
        const e=events[r][j],edge=edges[r];
        if(e.crossed)continue;
        if(x>=edge.x){e.crossed=true;e.edgeMM=(z-edge.top)*1000;continue}
        if(e.armed && !flex)e.released=true;
        if(!e.armed || e.touched || x<edge.x-.28){e.air=0;continue}
        if(e.released && flex)e.flex=true;
        e.air=e.flex && z>edge.base+.010?e.air+2:0;
        e.maxAir=Math.max(e.maxAir,e.air);
        if(e.air>=20)e.active=true;
      }
    }
  };
  let applied=Array(6).fill(0);
  // MuJoCo applies the previous command, with one control period of delay.
  return {events,track,setDelta:delta=>{applied=delta}};
}

for(const route of courses){
  if(process.argv[5] && route.id!==process.argv[5])continue;
  const edges=route.profile.flatMap(([x,top],i,arr)=>{
    const prev=arr[i-1];
    return prev && prev[0]===x && top>prev[1] ? [{x,base:prev[1],top,name:'ground_'+(i+1)}] : [];
  });
  if(edges.length!==4)continue;
  const wrapped=Object.create(M);
  const force=new M.DoubleBuffer(6);
  const sim=new Physics(wrapped,makeXML(xml,route));
  const enter=edges[0].x-.5,exit=edges.at(-1).x+.60;
  try {
    for(const v of speeds) {
      sim.reset();
      const p=new Pilot(weights);
      const {events,track,setDelta}=audit(sim,edges,force);
      wrapped.mj_step=(m,d)=>{M.mj_step(m,d);track(m,d)};
      let s,entry=null,finish=null,peak=0;
      const limit=10+Math.ceil((exit/v+3)*50);
      for(let i=0;i<limit;i++){
        const cmd=i<10?0:v;
        const control=p.act(sim.observe(cmd),cmd,0);
        const oldX=sim.d.qpos[0];
        s=sim.step(control);
        setDelta(control.delta);
        const at=x=>s.time-.02*(s.x-x)/(s.x-oldX);
        if(s.x>=enter && entry===null)entry=at(enter);
        peak=Math.max(peak,Math.abs(s.pitch));
        if(Math.cos(s.pitch)*Math.cos(s.roll)<Math.cos(.9))break;
        if(s.x>=exit){finish=at(exit);break}
      }
      const passed=finish!==null && events.flat().every(e=>e.crossed);
      const actual=passed?(exit-enter)/(finish-entry):null;
      const active=events.filter(row=>row.every(e=>e.active && e.crossed)).length;
      const speedOK=passed && Math.abs(actual/v-1)<=.10;
      const perAxle=events.map(row=>[row.slice(0,2),row.slice(2,4)].map(pair=>({
        active:pair.every(ev=>ev.active&&ev.crossed),
        airMS:Math.min(...pair.map(ev=>ev.maxAir)),
        edgeMM:pair.every(ev=>ev.crossed)?round(Math.min(...pair.map(ev=>ev.edgeMM))):null,
        upwardNs:round(pair[0].upward+pair[1].upward),
        normalNs:round(pair[0].normal+pair[1].normal)
      })));
      const total=k=>passed?round(events.flat().reduce((a,b)=>a+b[k],0)):null;
      measures.push({upwardNs:total('upward'),normalNs:total('normal'),perAxle,route:route.id,v,passed,actual:passed?round(actual):null,speedOK,active,
        pitchDeg:round(peak*180/Math.PI),endX:round(s.x)});
    }
  } finally {sim.dispose();force.delete()}
}
assert.equal(measures.length,(process.argv[5]?1:6)*speeds.length);
const passed=measures.filter(m=>m.passed);
console.log(JSON.stringify({trials:measures.length,passed:passed.length,
  within10:passed.filter(m=>m.speedOK).length,active:passed.filter(m=>m.active===4).length,
  both:passed.filter(m=>m.active===4 && m.speedOK).length,measures},null,2));
