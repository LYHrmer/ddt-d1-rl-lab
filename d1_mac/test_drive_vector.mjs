// Real WASM rollouts of the same Navigator used by drive(). The observer
// reads the free-base pose for metrics only. No base position enters the policy.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]||'.mac-cache/site');
const file=f=>readFileSync(resolve(dir,f),'utf8');
const local=f=>import(pathToFileURL(resolve(dir,f)).href);
const {loadMuJoCo,makeXML,Physics}=await local('drive_wasm.js');
const {Navigator}=await local('drive_adapter.js');
const params=JSON.parse(file('controller.json'));
const M=await loadMuJoCo('./mujoco');
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const report=[];

function run(name,command,options={}){
  const {route='flat',blind=false,frames=200}=options;
  const spec=params.courses.find(c=>c.id===route);
  const slalom=route==='slalom';
  const sim=new Physics(M,makeXML(xml,spec),route==='flat'?34:20);
  const nav=new Navigator(params,slalom);
  try{
    assert.equal(sim.rays.length,slalom?1080:600);
    if(blind)sim.depth=()=>[];
    let s;
    for(let i=0;i<10;i++)s=nav.step(sim);
    const x=s.x,y=s.y;
    let peakYaw=0,peakRoll=0,maxOffset=0,seen=0,combined=0,sideLifts=0,anchor;
    for(let i=0;i<frames;i++){
      const action=command(i);
      s=nav.step(sim,action);
      peakYaw=Math.max(peakYaw,Math.abs(s.yaw));
      peakRoll=Math.max(peakRoll,Math.abs(s.roll));
      maxOffset=Math.max(maxOffset,Math.abs(s.y));
      seen+=Number(nav.detected);
      if(nav.vx>.1&&Math.abs(nav.vy)>.04&&Math.abs(nav.yawRate)>.08)combined++;
      if(nav.vector.swing)sideLifts++;
      if(i===99)anchor=s.x;
      if(i===149)anchor=s.x-anchor;
      if(sim.obstacleHit||maxOffset>1.33||Math.cos(s.pitch)*Math.cos(s.roll)<Math.cos(.9)||
          (slalom&&s.x>=6.2))break;
    }
    const r={name,dx:s.x-x,dy:s.y-y,yaw:s.yaw*180/Math.PI,peakYaw:peakYaw*180/Math.PI,
      peakRoll:peakRoll*180/Math.PI,maxOffset,collision:sim.obstacleHit,detectedFrames:seen,
      combinedSeconds:.02*combined,legFlexTicks:sideLifts,elapsed:.02*(s.tick-10),
      cruiseMps:anchor,stopped:Math.hypot(s.vx,s.vy)<.05,vectorActive:nav.vector.active};
    report.push(r);
    assert.ok(maxOffset<=1.33&&peakRoll<.5&&Math.abs(s.pitch)<.5,name);
    return r;
  }finally{sim.dispose()}
}
const held=(speed,vy=0,yaw_rate=0)=>i=>i<150?{speed,vy,yaw_rate}:{};
for(const sign of [1,-1]){
  const side=run(sign>0?'Q':'E',held(0,sign*.18));
  assert.ok(side.stopped && !side.vectorActive && side.dy*sign>.38 && Math.abs(side.dx)<.05 &&
            Math.abs(side.yaw)<3 && side.peakYaw<6 && side.legFlexTicks>30,JSON.stringify(side));
  const diagonal=run(sign>0?'W+Q':'W+E',held(.6,sign*.18));
  assert.ok(diagonal.stopped && diagonal.dx>1.4 && diagonal.dy*sign>.3 && Math.abs(diagonal.yaw)<6,JSON.stringify(diagonal));
  const turn=run(sign>0?'W+A':'W+D',held(.6,0,sign*.45));
  assert.ok(turn.dx>.65&&turn.yaw*sign>45&&turn.dy*sign>.45,JSON.stringify(turn));
}
const fast=run('fast',held(2.2));
assert.ok(Math.abs(fast.cruiseMps-2.2)<.22 && fast.dx>5.5 && !fast.vectorActive,JSON.stringify(fast));
const resume=run('resume',i=>({speed:.6,vy:i<30?.18:0}));
assert.ok(!resume.vectorActive && resume.dx>1.8,JSON.stringify(resume));
const roll=()=>({speed:.6});
const avoid=run('slalom',roll,{route:'slalom',frames:1500});
assert.ok(avoid.dx>=6.2&&!avoid.collision&&avoid.detectedFrames>0&&avoid.combinedSeconds>.5,JSON.stringify(avoid));
const blind=run('blind',roll,{route:'slalom',frames:1500,blind:true});
assert.ok(blind.collision&&!blind.detectedFrames&&!blind.combinedSeconds,JSON.stringify(blind));
// Optional third argument reuses the Mac audit's held-out layouts. Copy
// only obstacle geometry to the MuJoCo scene, never to the controller.
if(process.argv[3]){
  const {holdout}=JSON.parse(readFileSync(process.argv[3],'utf8'));
  const spec=params.courses.find(c=>c.id==='slalom');
  for(const {learned:{seed,boxes}} of holdout){
    spec.boxes=boxes;
    const result=run('slalom-'+seed,roll,{route:'slalom',frames:1500});
    assert.ok(result.dx>=6.2&&!result.collision&&result.detectedFrames>0,JSON.stringify(result));
  }
}
console.log(JSON.stringify(report,null,2));
