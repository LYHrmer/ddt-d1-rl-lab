// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Joint} from './grip_online.js';

const [dir,mode='smoke',out='d1_mac/results/grip_joint_web']=process.argv.slice(2);
const local=file=>import(pathToFileURL(resolve(dir,file)).href);
const {Navigator}=await local('drive_adapter.js');
const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
const {applyRoad}=await local('grip_online.js');
const M=await loadMuJoCo('./mujoco');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const round=v=>v==null?null:Math.round(v*10000)/10000;
const sum=a=>a.reduce((x,y)=>x+y,0);
const write=(file,data)=>writeFileSync(resolve(out,file),JSON.stringify(data,null,2)+'\n');

// All candidate perturbations are exactly zero before a speed decrease.
// During screening only, restore that common simulation prefix and its audit.
// No state from either controller is used during final independent replays.
const cache=new Map();
const keys=['ax','ay','axleV','tick','v','speed','last','applied'];
const dynamic=['qpos','qvel','ctrl','qacc_warmstart','efc_force'];
function checkpoint(sim,nav,events,aux){
  const {p,...terrain}=nav.terrain;
  const {joint,...grip}=nav.grip;
  return structuredClone({terrain,grip,events,aux,
    body:Object.fromEntries(keys.map(k=>[k,sim[k]])),
    data:Object.fromEntries(dynamic.map(k=>[k,sim.d[k].slice()]))});
}
function resume(sim,nav,events,stored){
  const {terrain,grip,events:e,aux,body,data}=structuredClone(stored);
  for(const name of ['surface','grade'])
    Object.setPrototypeOf(terrain[name],Object.getPrototypeOf(nav.terrain[name]));
  Object.assign(nav.terrain,terrain);Object.assign(nav.grip,grip);
  events.forEach((row,i)=>row.forEach((s,j)=>Object.assign(s,e[i][j])));
  Object.assign(sim,body);
  sim.d.time=body.tick*.02;
  for(const k of dynamic.slice(0,-1))sim.d[k].set(data[k]);
  M.mj_forward(sim.m,sim.d);
  sim.d.qacc_warmstart.set(data.qacc_warmstart);
  sim.d.efc_force.set(data.efc_force);
  return aux;
}

function run({speed,end=speed,mu=null,low=.38,high=.72,offset=0,start=3,duration=1.3,route='stairs_80'},weights){
  const course=params.courses.find(c=>c.id===route);
  const edges=course.profile.flatMap(([x,top],i,a)=>{
    const prev=a[i-1];
    return prev&&prev[0]===x&&top>prev[1]?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
  });
  assert.equal(edges.length,4);
  const enter=edges[0].x-.5,exit=edges.at(-1).x+.60;
  const wrapped=Object.create(M),force=new M.DoubleBuffer(6);
  const sim=new Physics(wrapped,makeXML(xml,course));
  const deployed=['pair','smoke','confirm','ablate'].includes(mode);
  const nav=new Navigator({...params,gripReserve:undefined,gripJoint:deployed?weights:undefined});
  if(weights&&!deployed)
    nav.grip=new Joint({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,...weights});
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
    let gain=0,sumCmd=0,countCmd=0;
    const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
    const key=!deployed&&mode!=='train'&&end<speed?JSON.stringify([speed,end,mu,low,high,offset,start,duration,route]):'';
    const stop=Math.floor(start/.02);
    if(key&&cache.has(key)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      ({peak,ticks,entry,finish,gain,sumCmd,countCmd}=resume(sim,nav,events,cache.get(key)));
    }
    while(ticks<(deployed?2250:650)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      if(key&&ticks===stop&&!cache.has(key))
        cache.set(key,checkpoint(sim,nav,events,{peak,ticks,entry,finish,gain,sumCmd,countCmd}));
      const x0=sim.d.qpos[0];
      const command=speed+(end-speed)*Math.min(1,Math.max(0,(ticks*.02-start)/duration));
      if(entry!=null&&finish==null){sumCmd+=command;countCmd++}
      nav.step(sim,{speed:command});
      gain=Math.max(gain,nav.grip.gain||0);
      const x=sim.d.qpos[0];
      ticks++;
      if(entry===null&&x>=enter)entry=at(enter,x,x0);
      if(finish===null&&x>=exit)finish=at(exit,x,x0);
      peak=Math.max(peak,Math.abs(sim.pitch*180/Math.PI));
      if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9)){state='fallen';break}
      if(x<-2.4||Math.abs(sim.d.qpos[1])>course.width/2-.32){state='boundary';break}
      if(x>=exit+.10){state='finish';break}
    }
    const [edge,top]=[edges.at(-1).x,edges.at(-1).top];
    const passed=state==='finish'&&events.flat().every(e=>e.crossed)&&sim.wheels.every(w=>
      sim.d.geom_xpos[w*3]-sim.m.geom_size[w*3]>=edge&&sim.d.geom_xpos[w*3+2]>top);
    const actual=passed?(exit-enter)/(finish-entry):null;
    const active=events.filter(row=>row.every(e=>e.active&&e.crossed)).length;
    const impulse=sum(events.flat().map(e=>e.upward));
    const activeImpulse=sum(events.filter(row=>row.every(e=>e.active&&e.crossed)).flat().map(e=>e.upward));
    const stages=events.map(row=>({active:row.every(e=>e.active&&e.crossed),upwardNs:round(sum(row.map(e=>e.upward)))}));
    return {stages,shift:nav.grip.shift||0,gain:round(gain),air:events.map(row=>[row[0].maxAir,row[2].maxAir]),edgeNs:events.map(row=>[round(row[0].upward),round(row[2].upward)]),passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}



const archive=name=>JSON.parse(readFileSync(new URL('./results/grip_wide_web/'+name+'.json',import.meta.url)));
const old=archive('paired');
old.confirm=archive('confirmation');
const ramps=[...old.braking.rows,...old.confirm.rows];
const missed=ramps.filter(r=>!r.wide.passed);
const guarded=old.changes.rows.filter(c=>c.speed>c.end);
const seed=Number(process.argv[5]);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const avg=a=>a.length?sum(a)/a.length:null;
const dims=[.009,.014,.006,.01,.027,.052,.85,.032,.068,1.2,.03,.052,1.,.03,.053,1.2];
const score=r=>!r.passed?-52:r.active*4.-.053*r.upwardNs-.29*r.peak-6*(!r.speedOK);
const describe=r=>[r.passed?r.active:-1,r.upwardNs,r.peak,r.actual,r.speedOK,score(r)];
function jitter(){
 const x=u();
 return {speed:.55+.08*u(),end:.45+.08*u(),mu:x<.3?.36+.06*u():x<.6?'smooth':x<.8?'patch':null,
    start:2.65+.95*u(),duration:.80+.98*u()};
}
if(mode==='train'){
 const rows=[];
 let mean=dims.map(()=>0),sd=dims.map(d=>seed===3?d*.6:d);
 for(let epoch=0;epoch<12;epoch++){
  const batch=[];
  const cases=[missed[(epoch*3+seed)%14],missed[(epoch*3+seed+6)%14],missed[(epoch*3+seed+10)%14],
               epoch%2===0?guarded[(2*seed+epoch/2)%8]:jitter()];
  for(let i=0;i<14;i++){
    const joint=mean.map((v,j)=>Math.min(dims[j]*2.5,Math.max(-dims[j]*2.5,v+normal()*sd[j])));
    const stats=[];
    for(const c of cases){
      const r=run(c,{joint});
      stats.push(describe(r));
      if(!r.passed&&stats.length<3)break;
    }
    const scores=stats.map(s=>s[5]);
    const fitness=avg(scores)+.2*Math.min(...scores)+(scores.length===4?0:-20);
    batch.push({joint,fitness,stats});
  }
  batch.sort((a,b)=>b.fitness-a.fitness);
  const elite=batch.slice(0,5);
  mean=mean.map((v,j)=>.25*v+.75*avg(elite.map(e=>e.joint[j])));
  sd=sd.map((v,j)=>Math.max(.18*dims[j],.35*v+.65*Math.sqrt(avg(elite.map(e=>(e.joint[j]-mean[j])**2)))));
  rows.push(...batch);
  console.log(seed,epoch,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats));
  write('train'+seed+'.json',{seed,rows});
 }
}
const order=[10,8,2,13,0,4,11,6,3,9,5,1,7,12];
const trainingChecks=[guarded[1],...order.map(i=>missed[i]),...guarded.filter((_,i)=>i!==1)];
const grades=stats=>{
 const passed=stats.filter(r=>r[0]>=0);
 return {n:stats.length,losses:stats.length-passed.length,active:sum(passed.map(r=>r[0])),
   support:round(avg(passed.map(r=>r[1]))),speed:passed.filter(r=>r[4]).length,quality:round(avg(passed.map(r=>r[5])))};
};
if(mode==='screen'){
 const selected=[];
 const tab=read('train'+seed).rows.slice(0,seed===1?14:28);
 const picks=tab.map((r,i)=>({...r,i})).sort((a,b)=>b.fitness-a.fitness).slice(0,Number(process.argv[6]??24));
 for(const {joint,i} of picks){
  const stats=[];
  for(const c of trainingChecks){
    const r=describe(run(c,{joint}));stats.push(r);
    if(stats.filter(r=>r[0]<0).length>(selected.some(x=>x.losses===0)?0:1)||stats.length===1&&r[0]<2)break;
  }
  const row={seed,i,joint,stats,...grades(stats)};
  selected.push(row);
  console.log(seed,i,row.n,row.losses,row.active,row.support,row.speed);
  write('screen'+seed+'.json',{selected});
 }
}

if(mode==='cache'){
 for(const c of [trainingChecks[0],missed[0],missed[1],missed[4],missed[6]]){
   const m={joint:read('train2').rows[0].joint};
   const a=run(c,m),b=run(c,m);
   console.log(a.ticks,b.ticks,a.peak,b.peak,a.upwardNs,b.upwardNs);
   assert.deepEqual(a,b);
 }
}
const seeds=[1,2,3];
const trialCases=trainingChecks;
const shortlist=seed=>read('train'+seed).rows.map((t,i)=>({...t,seed,i})).filter(r=>r.stats.every(t=>t[0]>0)).sort((a,b)=>b.fitness-a.fitness);
if(mode==='rank'){
 const rows=[];
 const [part,total]=process.argv[6].split('/').map(Number);
 // The first exploratory ranking used the first four epochs of seeds
 // 1 and 2 and three epochs of the slower third run.
 const picks=seeds.flatMap(s=>shortlist(s).filter(c=>c.i<(s===3?3:4)*14).slice(0,7))
    .sort((a,b)=>b.fitness-a.fitness);
 for(const {seed:s,joint,i} of picks.filter((_,i)=>i%total===part)){
    const stats=[];
    for(const c of trialCases){
      const r=describe(run(c,{joint}));stats.push(r);
      if(r[0]<0||stats.length===1&&r[0]<2)break;
    }
    const row={seed:s,i,joint,stats,...grades(stats)};
    rows.push(row);console.log(s,i,row.n,row.losses,row.active,row.support,row.speed);
    write('rank'+seed+'_'+part+'.json',{rows});
 }
}

const NEW=1567139;
function trials(){
 const sets={};
 for(const [group,data] of Object.entries(old)){
  const key=group==='fresh'?'priorFresh':group;
  sets[key]=data.rows.map(({adaptive,wide,...settings})=>settings);
 }
 // Expose continuous rates, ramp offsets and split-friction transitions.
 // Four surfaces share each speed request. No sample in these groups is
 // available to the optimizer or retained for candidate selection.
 sets.fresh=[];
 rng=NEW;
 for(let i=0;i<32;i++){
   const low=.36+.06*u(),high=.67+.18*u(),offset=-.19+.38*u();
   const speed=.55+.09*u(),end=.45+.09*u(),start=2.55+1.20*u(),duration=.78+1.12*u();
   for(const mu of [null,low,'smooth','patch'])
     sets.fresh.push({speed,end,start,duration,mu,low,high,offset});
 }
 return sets;
}
const rounded=xs=>xs.length?round(avg(xs)):null;
function groupSummary(rows,key){
 const ok=rows.filter(r=>r[key].passed).map(r=>r[key]);
 const active=sum(ok.map(r=>r.active));
 return {n:rows.length,passed:ok.length,speedOK:ok.filter(r=>r.speedOK).length,active,
   allActive:ok.filter(r=>r.active===4).length,upwardNs:rounded(ok.map(r=>r.upwardNs)),
   activeNs:active?round(sum(ok.map(r=>r.activeNs))/active):null,peak:rounded(ok.map(r=>r.peak))};
}
function compare(rows,names=['wide','joint']){
 const ok=rows.filter(r=>names.every(k=>r[k].passed));
 const matched=ok.flatMap(r=>[0,1,2,3].flatMap(j=>names.every(k=>r[k].stages[j].active)?[names.map(k=>r[k].stages[j].upwardNs)]:[]));
 const summary={};
 for(const [i,k] of names.entries()){
   summary[k]={...groupSummary(rows,k),matched:groupSummary(ok,k),
    sharedActive:matched.length,sharedMeanNs:rounded(matched.map(u=>u[i]))};
 }
 if(names.length===2){
    const [a,b]=names;
    summary.fixed=rows.flatMap((r,i)=>!r[a].passed&&r[b].passed?[i]:[]);
    summary.lost=rows.flatMap((r,i)=>r[a].passed&&!r[b].passed?[i]:[]);
    summary.failed=rows.flatMap((r,i)=>!r[b].passed?[i]:[]);
 }
 return summary;
}
const policy=()=>JSON.parse(readFileSync(new URL('./results/grip_joint_web/policy.json',import.meta.url)));
const groups=trials();
function exact(previous,actual){
 for(const k of ['passed','actual','active','upwardNs','peak','ticks','activeNs','state','speedOK'])
    assert.equal(actual[k],previous[k],k);
}
const legacy=k=>old[k==='priorFresh'?'fresh':k];
const eligible=Object.entries(groups).flatMap(([g,rows])=>rows.map((c,i)=>({g,i,c})));
if(mode==='pair'){
 const [part,total]=process.argv[5].split('/').map(Number);
 const priority=['braking','confirm','changes','fresh'];
 const ordered=eligible.slice().sort((a,b)=>(priority.indexOf(b.g)>=0)-(priority.indexOf(a.g)>=0));
 const choices=ordered.filter((r,i)=>i%total===part);
 const rows=[];
 assert.deepEqual(params.gripJoint,policy());
 for(const {g,i,c} of choices){
   const wide=run(c,undefined),joint=run(c,params.gripJoint);
   if(g!=='fresh')exact(legacy(g).rows[i].wide,wide);
   if(!(c.speed>c.end))assert.deepEqual(joint,wide);
   rows.push({g,i,trial:{...c,wide,joint}});
   console.log(g,i,wide.state,joint.state,wide.active,joint.active);
 }
 write('pair'+part+'.json',{rows});
}
if(mode==='merge'){
 const result={},all=Array.from({length:seed},(_,i)=>read('pair'+i).rows).flat();
 assert.equal(all.length,eligible.length);
 for(const [k,scenarios] of Object.entries(groups)){
   const rows=scenarios.map((c,j)=>{
      const {wide,joint,...setting}=all.find(({g,i})=>g===k&&i===j).trial;
      assert.deepEqual(setting,c);
      return {...c,wide,joint};
   });
   result[k]={rows,stats:compare(rows)};
   console.log(k,JSON.stringify(result[k].stats));
 }
 const historical=[...result.braking.rows,...result.confirm.rows];
 const bySurface=rows=>Object.fromEntries(['dry','low','smooth','patch'].map(name=>
    [name,compare(rows.filter(c=>(c.mu==null?'dry':typeof c.mu==='number'?'low':c.mu)===name))]));
 result.bySurface={historical:bySurface(historical),fresh:bySurface(result.fresh.rows)};
 result.archive=compare(Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>result[g].rows));
 const missed=historical.filter(c=>!c.wide.passed);
 assert.equal(missed.length,14);
 result.historical=compare(historical);
 result.missed=compare(missed);
 result.seed=NEW;
 write('paired.json',result);
}
function proposals(epochs){
 return seeds.flatMap(s=>shortlist(s).filter(r=>r.i<epochs*14&&r.i>=(epochs-3)*14).slice(0,9))
   .sort((a,b)=>b.fitness-a.fitness);
}
const quick=[trialCases[0],missed[0],...trialCases.slice(1).filter(r=>r!==missed[0])];
if(mode==='fast'){
 const [part,total]=process.argv[6].split('/').map(Number);
 const list=proposals(seed);
 const rows=[];
 for(const {seed:s,i,joint} of list.filter((_,j)=>j%total===part)){
   const stats=[];
   for(const c of quick){
     const r=describe(run(c,{joint}));stats.push(r);
     if(r[0]<0||stats.length===1&&r[0]<3||sum(stats.map(t=>t[0]))<3*stats.length-1)break;
   }
   const row={seed:s,i,joint,stats,...grades(stats)};
   rows.push(row);console.log(s,i,row.n,row.losses,row.active,row.support,row.speed);
   write('fast'+seed+'_'+part+'.json',{rows});
 }
}
const safe=ramps.filter(r=>r.wide.passed);
if(mode==='check'){
 const [s,i]=process.argv[5].split('/').map(Number);
 const {joint}=read('train'+s).rows[i];
 const cases=safe.filter((_,i)=>i%4===0);
 const stats=[];
 for(const c of cases){
    const r=describe(run(c,{joint}));stats.push(r);
    console.log(s,i,stats.length,...r);
    if(stats.filter(t=>t[0]<0).length>=4)break;
 }
 const r={seed:s,i,joint,stats,...grades(stats)};
 console.log(s,i,r.n,r.losses,r.active,r.support);
 write('check'+s+'_'+i+'.json',r);
}

// Repeat all 144 development ramps and all 128 fresh ramps.
const ablationCases=eligible.filter(({g})=>['braking','confirm','fresh'].includes(g));
if(mode==='ablate'){
 const [part,total]=process.argv[5].split('/').map(Number);
 const rows=[];
 assert.deepEqual(params.gripJoint,policy());
 const mask=f=>({joint:params.gripJoint.joint.map((x,i)=>f(i)?x:0)});
 for(const {g,i,c:trial} of ablationCases.filter((_,i)=>i%total===part)){
   const actionOnly=run(trial,mask(i=>i>=4));
   const timingOnly=run(trial,mask(i=>i<4));
   rows.push({g,i,actionOnly,timingOnly});
   console.log(g,i,actionOnly.state,timingOnly.state);
 }
 write('ablate'+part+'.json',{rows});
}
if(mode==='combine'){
 const data=read('paired'),all=Array.from({length:seed},(_,i)=>read('ablate'+i).rows).flat();
 assert.equal(all.length,ablationCases.length);
 const tests=ablationCases.map(({g,i})=>{
   const {wide,joint}=data[g].rows[i];
   const {actionOnly,timingOnly}=all.find(r=>r.g===g&&r.i===i);
   return {g,i,wide,timingOnly,actionOnly,joint};
 });
 const result={};
 for(const group of ['historical','missed','fresh']){
   const rows=tests.filter(t=>(t.g==='fresh')===(group==='fresh')&&(group!=='missed'||!t.wide.passed));
   result[group]=compare(rows,['wide','timingOnly','actionOnly','joint']);
 }
 write('ablation.json',{stats:result,rows:all});
}
if(mode==='smoke'){
 const paired=read('paired');
 assert.deepEqual(params.gripJoint,policy());
 for(const r of [...paired.braking.rows,...paired.confirm.rows].filter(r=>!r.wide.passed)
    .concat(paired.surface.rows[0],paired.changes.rows[1])){
   assert.deepEqual(run(r,params.gripJoint),r.joint);
 }
 for(const {g,i,c} of eligible){
   const {wide,joint,...setting}=paired[g].rows[i];
   assert.deepEqual(setting,c);
   if(g!=='fresh')exact(legacy(g).rows[i].wide,wide);
   if(!(c.speed>c.end))assert.deepEqual(wide,joint);
 }
 for(const g of Object.keys(groups))assert.deepEqual(compare(paired[g].rows),paired[g].stats);
 const ablation=read('ablation');
 assert.equal(ablation.rows.length,ablationCases.length);
 assert.deepEqual(read('training').joint,policy().joint);
 console.log('PASS joint training anchors, ramp definitions and archived statistics');
}

// Keep screening decisions reproducible even when jobs run concurrently.
// "i" counts proposals after descending fitness sort inside each epoch.
if(mode==='archive'){
 const summarize=({seed,i,n,losses,active,support,speed,quality})=>
    ({seed,i,n,losses,active,support,speed,quality});
 const exploratory=seeds.flatMap(s=>read('screen'+s).selected).map(summarize);
 const first=read('rank4_0').rows.map(summarize);
 const final=[0,1].flatMap(i=>read('fast6_'+i).rows).map(summarize);
 const checks=['3_17','1_42','2_58','3_58'].map(x=>summarize(read('check'+x)));
 const finalists=final.filter(c=>c.n===22&&!c.losses).map(c=>{
   const guard=checks.find(r=>r.seed===c.seed&&r.i===c.i);
   assert.equal(guard.n,33);
   return {seed:c.seed,i:c.i,passed:c.n+guard.n-guard.losses,
      active:c.active+guard.active,speed:c.speed+guard.speed,
      support:round((c.support*c.n+guard.support*(guard.n-guard.losses))/(c.n+guard.n-guard.losses))};
 });
 const chosen=finalists.filter(c=>c.passed>=54).sort((a,b)=>b.active-a.active||a.support-b.support)[0];
 const {joint}=read('train'+chosen.seed).rows[chosen.i];
 assert.deepEqual(policy(),{joint});
 const training=seeds.map(seed=>{
    const epochs=[],rows=read('train'+seed).rows;
    assert.equal(rows.length,168);
    for(let e=0;e<12;e++){
       const batch=rows.slice(e*14,(e+1)*14);
       epochs.push({epoch:e,episodes:sum(batch.map(c=>c.stats.length)),
          best:round(batch[0].fitness),elite:rounded(batch.slice(0,5).map(c=>c.fitness)),
          stoppedEarly:batch.filter(r=>r.stats.length<4).length});
    }
    return {seed,episodes:sum(epochs.map(e=>e.episodes)),epochs};
 });
 const screening={exploratory,first,final,checks};
 const archive={training,screening,finalists,chosen,
    proposalEpisodes:sum(training.map(t=>t.episodes)),screeningEpisodes:sum(Object.values(screening).flat().map(c=>c.n)),
    selectionEpochs:6,proposalsPerEpoch:14,eliteCount:5,joint};
 write('training.json',archive);
 console.log('Selected',chosen,'training',archive.proposalEpisodes,'screening',archive.screeningEpisodes);
}
