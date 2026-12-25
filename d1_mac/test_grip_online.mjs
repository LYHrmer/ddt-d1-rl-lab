// Compare the published launch-only controller and the continuously updated
// controller. Vary friction after warmup, leaving all other parameters unchanged.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]);
const local=file=>import(pathToFileURL(resolve(dir,file)).href);
const {Navigator}=await local('drive_adapter.js');
const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
const M=await loadMuJoCo('./mujoco');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
delete params.gripJoint;delete params.gripWide;
delete params.gripAdaptive;
delete params.gripLoad; // Freeze this historical comparison at 3b2dbe0.
assert.equal(new Navigator({...params,grip:undefined}).grip,null);
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const route=params.courses.find(r=>r.id==='stairs_80');
const steps=route.profile.filter(([x,z],i,a)=>i&&x===a[i-1][0]&&z>a[i-1][1]);
assert.equal(steps.length,4);

const {applyRoad}=await local('grip_online.js');
function run(speed,mu,on,filter){
  const nav=new Navigator(on?params:{...params,gripOnline:undefined}),sim=new Physics(M,makeXML(xml,route),20,false);
  assert.ok(nav.grip);
  if(on)assert.ok(nav.grip.sense);
  // Select the gait first with the native input filter, then qualify the
  // web recontact filter separately. No override for the final paired test.
  if(filter==='native'){
    nav.grip.integrate=function(peak){this.filtered=.62*this.filtered+.38*peak};
  }else if(filter){
    const integrate=nav.grip.integrate.bind(nav.grip);
    nav.grip.integrate=peak=>integrate(peak,...filter);
  }
  try {
    sim.state=()=>null;
    for(let i=0;i<10;i++)nav.step(sim);
    if(typeof mu==='number'){
      for(let i=0;i<sim.m.ngeom;i++){
        if(sim.m.geom_bodyid[i]===0||sim.wheels.includes(i))sim.m.geom_friction[3*i]=mu;
      }
    }
    const seen=new Set();
    const xs=()=>sim.wheels.map(w=>sim.d.geom_xpos[w*3]);
    let prev=xs(),peak=0,state='timeout',ticks=0;
    while(ticks<2250){
      if(typeof mu==='string')applyRoad(sim,mu);
      nav.step(sim,{speed});
      ticks++;
      const current=xs();
      for(const [i,[x]] of steps.entries())for(const [j,w] of current.entries()){
        if(prev[j]<x&&x<=w)seen.add(4*i+j);
      }
      prev=current;
      peak=Math.max(peak,Math.abs(sim.pitch*180/Math.PI));
      if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9)){state='fallen';break}
      if(sim.d.qpos[0]<-2.4||Math.abs(sim.d.qpos[1])>route.width/2-.32){state='boundary';break}
      if(sim.d.qpos[0]>=steps.at(-1)[0]+.70){state='finish';break}
    }
    const [edge,top]=steps.at(-1);
    const passed=state==='finish'&&seen.size===16&&sim.wheels.every(w=>
      sim.d.geom_xpos[w*3]-sim.m.geom_size[w*3]>=edge&&sim.d.geom_xpos[w*3+2]>top);
    return {passed,state,ticks,seen:seen.size,peak,active:nav.grip?.active??0};
  }finally{sim.dispose()}
}

if(process.argv[3]==='--select'){
  const root=resolve(process.argv[4]??'d1_mac/results/grip_online');
  const proposals=JSON.parse(readFileSync(resolve(root,'training.json'))).selection.control;
  const conditions=[.38,'smooth','patch'].flatMap(mu=>[.60,.72,.77,.80].map(v=>[v,mu]));
  const candidates=proposals.map(control=>{
    params.gripOnline.webControl=control;
    const trials=conditions.map(([v,mu])=>run(v,mu,true,'native'));
    const count=trials.filter(r=>r.passed).length;
    const score=100*count-Math.max(...trials.map(r=>r.peak))-trials.reduce((a,r)=>a+r.peak,0)/trials.length;
    console.log(count,score,control[0]);
    return {control,score,trials};
  });
  const best=candidates.reduce((a,b)=>a.score>b.score?a:b);
  const policy=JSON.parse(readFileSync(resolve(root,'policy.json')));
  policy.webControl=best.control;
  writeFileSync(resolve(root,'policy.json'),JSON.stringify(policy,null,2)+'\n');
  writeFileSync(resolve(root,'web_selection.json'),JSON.stringify({conditions,candidates},null,2)+'\n');
  console.log({control:best.control,score:best.score});
  process.exit(0);
}
if(process.argv[3]==='--filter'){
  const conditions=[[.77,'smooth'],[.55,'smooth'],[.50,null],[.45,null],[.55,.38],
                    [.55,.36],[.50,.4],[.8,null],[.8,.38],[.72,.38]];
  const candidates=[];
  for(const alpha of [.4,.49,.55,.58,.65,.75])for(const sensitivity of [1.3,1.65,1.9,2.4,3]){
    const active=[];
    for(const [v,mu] of conditions){
      const r=run(v,mu,true,[alpha,sensitivity]);
      active.push(r.passed?r.active:-1);
      if(!r.passed)break;
    }
    candidates.push({alpha,sensitivity,active});
  }
  const total=c=>c.active.reduce((a,b)=>a+b,0);
  const winner=candidates.filter(c=>!c.active.includes(-1)).sort((a,b)=>total(a)-total(b))[0];
  assert.deepEqual([winner.alpha,winner.sensitivity],[.49,1.3]);
  console.log(JSON.stringify({conditions,candidates,winner},null,2));
  process.exit(0);
}
const results=[];
for(const mu of [.38,null,'smooth','patch',.36,.40])for(const speed of [.50,.55,.60,.65,.70,.72,.75,.77,.80]){
  const old=run(speed,mu,false),current=run(speed,mu,true);
  results.push({mu,speed,old,new:current});
  console.error(mu,speed,old.state,current.state,current.peak.toFixed(2),current.active);
}
assert.ok(results.every(r=>r.new.passed));
console.log(JSON.stringify(results,null,2));
