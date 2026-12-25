// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Load} from './grip_online.js';

const [dir,mode='pair',out='d1_mac/results/grip_web']=process.argv.slice(2);
const local=file=>import(pathToFileURL(resolve(dir,file)).href);
const {Navigator}=await local('drive_adapter.js');
const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
const {applyRoad}=await local('grip_online.js');
const M=await loadMuJoCo('./mujoco');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
delete params.gripJoint;delete params.gripWide;
delete params.gripAdaptive;
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const round=v=>Math.round(v*10000)/10000;
const sum=a=>a.reduce((x,y)=>x+y,0);
const write=(file,data)=>writeFileSync(resolve(out,file),JSON.stringify(data,null,2)+'\n');

function run({speed,mu=null,route='stairs_80'},weights,collect){
  const course=params.courses.find(c=>c.id===route);
  const edges=course.profile.flatMap(([x,top],i,a)=>{
    const prev=a[i-1];
    return prev&&prev[0]===x&&top>prev[1]?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
  });
  assert.equal(edges.length,4);
  const enter=edges[0].x-.5,exit=edges.at(-1).x+.60;
  const wrapped=Object.create(M),force=new M.DoubleBuffer(6);
  const sim=new Physics(wrapped,makeXML(xml,course));
  const nav=new Navigator({...params,gripLoad:weights});
  if(weights&&mode!=='pair'){
    const calibration=mode==='stall'?{}:{minRise:.063,ramp:.012};
    nav.grip=new Load({...params.gripOnline,...weights,...calibration});
  }
  try {
    const {events,track,setDelta}=audit(M,sim,edges,force);
    wrapped.mj_step=(m,d)=>{
      M.mj_step(m,d);
      const u=sim.applied;
      setDelta([0,.4*u[2],0,0,.4*u[10],0]);
      track(m,d);
    };
    sim.state=()=>null;
    for(let i=0;i<10;i++)nav.step(sim);
    if(typeof mu==='number'){
      for(let i=0;i<sim.m.ngeom;i++){
        if(sim.m.geom_bodyid[i]===0||sim.wheels.includes(i))sim.m.geom_friction[3*i]=mu;
      }
    }
    let peak=0,state='timeout',ticks=0,entry=null,finish=null;
    const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
    while(ticks<(mode==='pair'?2250:650)){
      if(typeof mu==='string')applyRoad(sim,mu);
      const x0=sim.d.qpos[0];
      nav.step(sim,{speed});
      const x=sim.d.qpos[0];
      ticks++;
      if(entry===null&&x>=enter)entry=at(enter,x,x0);
      if(finish===null&&x>=exit)finish=at(exit,x,x0);
      peak=Math.max(peak,Math.abs(sim.pitch*180/Math.PI));
      if(collect&&entry&&!finish)collect(sim,nav);
      if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9)){state='fallen';break}
      if(x<-2.4||Math.abs(sim.d.qpos[1])>course.width/2-.32){state='boundary';break}
      if(x>=exit+.10){state='finish';break}
    }
    const [edge,top]=[edges.at(-1).x,edges.at(-1).top];
    const passed=state==='finish'&&events.flat().every(e=>e.crossed)&&sim.wheels.every(w=>
      sim.d.geom_xpos[w*3]-sim.m.geom_size[w*3]>=edge&&sim.d.geom_xpos[w*3+2]>top);
    const actual=passed?(exit-enter)/(finish-entry):null;
    const air=events.map(row=>[0,2].map(i=>Math.min(row[i].maxAir,row[i+1].maxAir)));
    const active=events.filter(row=>row.every(e=>e.active&&e.crossed)).length;
    const impulse=sum(events.flat().map(e=>e.upward));
    return {passed,state,ticks,active,air,peak:round(peak),speedOK:passed&&Math.abs(actual/speed-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}

const low=[.50,.55,.45],high=[.60,.65,.70,.72,.75,.77,.80];
const settings=[null,.38,'smooth','patch',.36,.40];
const across=(speeds,surfaces)=>surfaces.flatMap(mu=>speeds.map(speed=>({speed,mu})));
const path=name=>resolve(out,name+'.json');
const read=name=>JSON.parse(readFileSync(path(name)));
const n=14;
const zeros=k=>Array(k).fill(0);
const avg=a=>sum(a)/a.length;
const fitCases=across(low,[null,.38,'smooth','patch']);
// Fit a ridge predictor on previous-policy trajectories. Mask intervals with
// negligible support, for which the front share would be ill-conditioned.
function fit(){
  const A=Array.from({length:n},(_,i)=>zeros(n+1).map((_,j)=>i===j?.5:0));
  const model={loadControl:zeros(10),loadEstimator:zeros(n)};
  let samples=0;
  for(const c of fitCases)run(c,model,(s,nav)=>{
    const f=s.wheelFeedback().force,total=sum(f);
    if(total<30)return;
    const x=nav.grip.features,y=(f[0]+f[1])/total;
    samples++;
    for(let i=0;i<n;i++){
      for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j];
      A[i][n]+=x[i]*y;
    }
  });
  // Gauss-Jordan on a regularized positive definite matrix.
  for(let i=0;i<n;i++){
    const d=A[i][i];
    for(let j=i;j<=n;j++)A[i][j]/=d;
    for(let k=0;k<n;k++)if(k!==i){
      const t=A[k][i];
      for(let j=i;j<=n;j++)A[k][j]-=t*A[i][j];
    }
  }
  model.loadEstimator=A.map(row=>row[n]);
  return {samples,...model};
}
if(mode==='fit')write('model.json',fit());
const score=(r,c)=>{
  if(!r.passed)return -65;
  const axles=r.air.flat();
  return 5*r.active+1.8*sum(axles.map(x=>Math.min(1,x/20)))+
    .4*sum(axles.map(x=>Math.min(1,x/50)))-.55*r.peak-.032*r.upwardNs-
    25*Math.abs(r.actual/c.speed-1)-5*Number(!r.speedOK);
};
if(mode==='train'){
  const model=read('model'),seed=Number(process.argv[5]);
  let rng=seed;
  const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
  const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
  const joint=seed>=8000;
  const bounds=joint?[.022,.048,.030,.65,.65,.028,.051,.033,.65,.65,.019,.018,.015,.017]:
    [.035,.09,.070,1.6,1.6,.045,.100,.070,1.6,1.6];
  const training=[{speed:.5},{speed:.55},{speed:.45},{speed:.50,mu:.38}];
  let mean=joint?[0,0,0,0,0,0,0,0,0,0,.03,.03,0,0]:zeros(10),std=bounds.slice();
  const rows=[];
  for(let g=0;g<10;g++){
    const batch=[];
    for(let i=0;i<15;i++){
      const loadControl=std.map((s,k)=>Math.max(-2.5*bounds[k],Math.min((k>9?4:2.5)*bounds[k],mean[k]+normal()*s)));
      const results=[];
      for(const c of training){
        const r=run(c,{...model,loadControl});
        results.push(r);
        if(!r.passed)break;
      }
      const scores=results.map((r,j)=>score(r,training[j]));
      const fitness=avg(scores)+.35*scores[0]+.4*Math.min(...scores);
      const summary=results.map(r=>[r.passed?r.active:-1,r.peak,r.actual]);
      batch.push({loadControl,fitness,summary});
    }
    batch.sort((a,b)=>b.fitness-a.fitness);
    const elite=batch.slice(0,4);
    mean=mean.map((v,k)=>.25*v+.75*avg(elite.map(a=>a.loadControl[k])));
    std=std.map((s,k)=>Math.max(.12*bounds[k],.30*s+.70*Math.sqrt(avg(elite.map(a=>(a.loadControl[k]-mean[k])**2)))));
    rows.push(...batch);
    console.log(g,round(batch[0].fitness),JSON.stringify(batch[0].summary));
    write('train'+seed+'.json',{training,seed,rows});
  }
}
const guards=[...across([.5,.55],[.4,.36,'patch','smooth',.38]),...low.map(speed=>({speed})),
  ...low.flatMap(speed=>['stairs_70','uneven'].map(route=>({route,speed}))),...across([.45],[.38,'smooth','patch'])];
if(mode==='select'){
  const pool=process.argv.slice(5).flatMap(seed=>read('train'+seed).rows.map((r,i)=>({...r,seed,i})));
  const candidates=pool.filter(r=>r.fitness>0&&r.summary[0][0]===4&&r.summary[0][1]<19&&
    r.summary[0][2]>=.45&&r.summary[0][2]<=.55).sort((a,b)=>b.fitness-a.fitness).slice(0,15);
  const trials=[];
  for(const row of candidates){
    const results=[];
    for(const c of guards){
      const r=run(c,{...read('model'),loadControl:row.loadControl});
      results.push(r);
      if(!r.passed)break;
    }
    const scores=results.map((r,j)=>score(r,guards[j]));
    const active=results.map(r=>r.passed?r.active:-1);
    const ok=results.every(r=>r.passed);
    const fitness=ok?avg(scores)+.3*Math.min(...scores)+.12*row.fitness:-100;
    console.log(row.seed,row.i,round(fitness),JSON.stringify(active));
    trials.push({...row,active,rank:fitness});
    write('select.json',{guards,trials});
  }
}
function summarize(rows,key){
  const records=rows.map(r=>r[key]);
  return {n:records.length,passed:records.filter(r=>r.passed).length,
    fourActive:records.filter(r=>r.passed&&r.active===4).length,
    active:sum(records.map(r=>r.active)),within10:records.filter(r=>r.speedOK).length,
    meanPeak:round(avg(records.map(r=>r.peak))),meanUpwardNs:round(avg(records.map(r=>r.upwardNs)))};
}
if(mode==='pair'){
  const model=params.gripLoad;
  assert.ok(model);
  const tests={
    surface:across([.5,.55,...high],settings),
    terrain:low.flatMap(speed=>['stairs_50','stairs_60','stairs_70','stairs_80','mixed_60','uneven']
      .map(route=>({route,speed}))),
    holdout:across([.458,.473,.493,.508,.523,.547,.561,.582],[null,.377,'smooth','patch']),
    shifted:across([.462,.481,.516,.534,.569,.588],[null,.39,'smooth','patch'])
  };
  const groups={};
  const subset=process.argv[5];
  for(const [name,cases] of Object.entries(tests)){
    if(subset&&subset!==name)continue;
    const errors=[],rows=[];
    for(const c of cases){
      const assess=(s,n)=>{
        const f=s.wheelFeedback().force,total=sum(f);
        if(total<30)return;
        const y=(f[0]+f[1])/total;
        errors.push([Math.abs(y-n.grip.frontShare),Math.abs(y-n.grip.share)]);
      };
      const row={...c,old:run(c,undefined),current:run(c,model,assess)};
      rows.push(row);
    }
    const metrics={observations:errors.length,modelMAE:round(avg(errors.map(e=>e[0]))),
      holdMAE:round(avg(errors.map(e=>e[1]))),
      modelRMSE:round(Math.sqrt(avg(errors.map(e=>e[0]**2)))),
      holdRMSE:round(Math.sqrt(avg(errors.map(e=>e[1]**2))))};
    const summary={old:summarize(rows,'old'),current:summarize(rows,'current'),metrics};
    groups[name]={summary,rows};
    console.log(name,JSON.stringify(summary));
    write((subset??'paired')+'.json',groups);
  }
  if(subset){
    assert.ok(groups[subset],'Unknown evaluation partition');
    process.exit(0);
  }
  assert.ok(groups.surface.rows.every(r=>r.current.passed));
  assert.ok(groups.terrain.rows.every(r=>r.current.passed));
  const focus=groups.surface.rows.find(c=>c.mu===null&&c.speed===.5);
  assert.equal(focus.old.active,1);
  assert.equal(focus.current.active,4);
  assert.ok(focus.current.peak<focus.old.peak&&focus.current.speedOK);
}
const stallArchive=()=>JSON.parse(readFileSync(new URL('./results/grip_web/stall.json',import.meta.url)));
if(mode==='stall'){
  const {conditions,candidates,winner}=stallArchive(),eligible=[];
  for(const row of candidates){
    const attempts=[];
    for(const c of conditions){
      const r=run(c,{...params.gripLoad,stallControl:row.candidate});
      attempts.push([r.passed,r.actual,r.peak]);
      if(!r.passed)break;
    }
    assert.deepEqual(attempts,row.results);
    if(attempts.every(a=>a[0]))eligible.push(row.index);
  }
  assert.deepEqual(eligible,[winner]);
  console.log('Verified',candidates.length,'stall candidates');
}
if(mode==='release'){
  const {guards,trials}=read('select');
  const refinement=[read('search0'),read('search1')];
  const finalists=refinement.flatMap(part=>part.hits);
  const winner=finalists.filter(t=>t.rank>-100).sort((a,b)=>b.rank-a.rank)[0];
  assert.ok(winner,'No eligible web policy');
  const training=process.argv.slice(5).map(seed=>{
    const {training,rows}=read('train'+seed);
    const generations=[];
    for(let i=0;i<rows.length;i+=15){
      const group=rows.slice(i,i+15);
      generations.push({rollouts:sum(group.map(row=>row.summary.length)),best:group[0]});
    }
    return {seed,training,generations};
  });
  write('training.json',{fitCases,training,selection:{guards,trials},
    refinement:{baseSeed:8301,baseIndex:90,conditions:refinement[0].training,finalists,winnerScale:winner.scale}});
  const stall=stallArchive();
  write('policy.json',{...read('model'),loadControl:winner.loadControl,
    stallControl:stall.candidates[stall.winner].candidate});
  console.log('Selected',winner.scale,round(winner.rank));
}
if(mode==='refine'){
  // Start with the longest passing prefix on the ordered guard set.
  const {loadControl}=read('select').trials.sort((a,b)=>b.active.length-a.active.length)[0];
  const parent=read('model');
  const hits=[];
  const training=[{speed:.5},{speed:.45,mu:.38},{speed:.55,mu:.36},{speed:.45},{speed:.55},...guards.slice(0,3),
    ...guards.slice(4,10),...guards.slice(19),...guards.slice(13,19)];
  const split=Number(process.argv[5]);
  const scales=[.95,.975,1.025,.9,1.05,.85,1.1,.925,.99,1.01,.96,1.04,.94,.98,1.02,.97,1.03,.93,1.07,.88,1.12];
  for(let i=split;i<scales.length;i+=2){
    const weights={...parent,loadControl:loadControl.map(x=>x*scales[i])};
    const results=[];
    for(const c of training){
      const r=run(c,weights);
      results.push(r);
      if(!r.passed||results.length===1&&(r.active!==4||r.peak>19||!r.speedOK))break;
    }
    const active=results.map(r=>r.passed?r.active:-1);
    const ok=results.length===training.length&&results.every(r=>r.passed);
    const scores=results.map((r,j)=>score(r,training[j]));
    const fitness=ok?avg(scores)+.3*Math.min(...scores):-100;
    console.log(i,scales[i],round(fitness),JSON.stringify(active));
    hits.push({loadControl:weights.loadControl,active,rank:fitness,scale:scales[i]});
    write('search'+split+'.json',{training,hits});
  }
}
if(mode==='ablate'){
  const w={...params.gripLoad,stallControl:undefined}; // isolate pre-guard timing and share feedback
  const cases=across(low,[null,.38,'smooth','patch']);
  const rows=[];
  for(const c of cases){
    const hold={...w,loadEstimator:[.5,1,...zeros(12)]};
    const fixed={...w,loadEstimator:[.5,...zeros(13)]};
    const noLead={...w,loadControl:w.loadControl.slice(0,10)};
    rows.push({...c,old:run(c,undefined),noLead:run(c,noLead),hold:run(c,hold),fixed:run(c,fixed),full:run(c,w)});
  }
  const summary=Object.fromEntries(['old','noLead','hold','fixed','full'].map(k=>[k,summarize(rows,k)]));
  write('ablation.json',{summary,rows});
  console.log(summary);
}
