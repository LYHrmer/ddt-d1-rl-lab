// Pair identical WASM physics with and without the residual. Warm up before
// changing friction. Mass, inertia and damping are unchanged in this challenge.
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
assert.equal(new Navigator({...params,grip:undefined}).grip,null);
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const route=params.courses.find(r=>r.id==='stairs_80');
const steps=route.profile.filter(([x,z],i,a)=>i&&x===a[i-1][0]&&z>a[i-1][1]);
assert.equal(steps.length,4);

function run(speed,mu,on){
  const nav=new Navigator({...params,gripOnline:undefined}),sim=new Physics(M,makeXML(xml,route),20,false);
  assert.ok(nav.grip);
  if(!on)nav.grip=null;
  try {
    sim.state=()=>null;
    for(let i=0;i<10;i++)nav.step(sim);
    if(mu!==null){
      for(let i=0;i<sim.m.ngeom;i++){
        if(sim.m.geom_bodyid[i]===0||sim.wheels.includes(i))sim.m.geom_friction[3*i]=mu;
      }
    }
    const seen=new Set();
    const xs=()=>sim.wheels.map(w=>sim.d.geom_xpos[w*3]);
    let prev=xs(),peak=0,state='timeout',ticks=0;
    while(ticks<2250){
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

// The browser uses a different base gait. Select a native CEM finalist
// again against the browser dynamics, with a distinct evaluation grid.
if(process.argv[3]==='--select'){
  const root=resolve(process.argv[4]??'d1_mac/results/grip_stairs');
  const proposals=JSON.parse(readFileSync(resolve(root,'training.json'))).selection.control;
  const conditions=[.6,.70,.72,.75,.77,.80];
  const candidates=proposals.map(control=>{
    params.grip.webControl=control;
    const trials=conditions.map(speed=>run(speed,.38,true));
    const count=trials.filter(r=>r.passed).length;
    const score=100*count-Math.max(...trials.map(r=>r.peak));
    return {control,score,trials};
  });
  const best=candidates.reduce((a,b)=>a.score>b.score?a:b);
  assert.ok(best.trials.every(t=>t.passed));
  const policy=JSON.parse(readFileSync(resolve(root,'policy.json')));
  policy.webControl=best.control;
  writeFileSync(resolve(root,'policy.json'),JSON.stringify(policy,null,2)+'\n');
  writeFileSync(resolve(root,'web_selection.json'),JSON.stringify({mu:.38,conditions,candidates},null,2)+'\n');
  console.log({control:best.control,score:best.score});
  process.exit(0);
}

const results=[];
for(const mu of [.38,null,.36,.40])for(const speed of [.50,.55,.60,.65,.70,.72,.75,.77,.80]){
  const old=run(speed,mu,false),current=run(speed,mu,true);
  if(mu===null)assert.deepEqual(old,current);
  results.push({mu,speed,old,new:current});
  console.error(mu,speed,old.state,current.state,current.peak.toFixed(2),current.active);
}
assert.ok(results.filter(r=>r.mu===.38).every(r=>r.new.passed));
assert.equal(results.find(r=>r.mu===.38&&r.speed===.8).old.state,'fallen');
console.log(JSON.stringify(results,null,2));
