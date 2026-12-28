// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Margin} from './grip_online.js';

const [dir,mode='smoke',out='d1_mac/results/grip_margin_web']=process.argv.slice(2);
const stages=['cache','train','rank','cross','hold','remaining','freeze','pair','merge','ablate','contrast','smoke'];
assert.ok(dir&&stages.includes(mode),'Expected a site directory and a stage from GRIP_MARGIN_WEB.md');
const local=file=>import(pathToFileURL(resolve(dir,file)).href);
const {Navigator}=await local('drive_adapter.js');
const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
const {applyRoad}=await local('grip_online.js');
const M=await loadMuJoCo('./mujoco');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const round=v=>v==null?null:Math.round(v*10000)/10000;
const sum=a=>a.reduce((x,y)=>x+y,0);
const write=(file,data)=>writeFileSync(resolve(out,file),JSON.stringify(data,null,['paired.json','ablation.json'].includes(file)?0:2)+'\n');

// All candidate perturbations are exactly zero before a speed decrease.
// During screening only, restore that common simulation prefix and its audit.
// No state from either controller is used during final independent replays.
const cache=new Map();
const keys=['ax','ay','axleV','tick','v','speed','last','applied'];
const dynamic=['qpos','qvel','ctrl','qacc_warmstart','efc_force'];
function checkpoint(sim,nav,events,aux){
  const {p,...terrain}=nav.terrain;
  const {marginPolicy,marginAlt,marginTree,...grip}=nav.grip;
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
  const deployed=['pair','smoke','ablate'].includes(mode);
  const nav=new Navigator({...params,gripPhase:undefined,gripMargin:deployed?weights:undefined});
  if(weights&&!deployed)
    nav.grip=new Margin({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,...params.gripJoint,...params.gripReserve,...params.gripAxle,...weights});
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
    let gain=0,sumCmd=0,countCmd=0,sumErr=0,prevLoad=null,variation=0,frontCapMs=0,rearCapMs=0;
    let frontNegMs=0,rearNegMs=0,reserveCost=0,errors=[];
    const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
    const key=!deployed&&end<speed?JSON.stringify([speed,end,mu,low,high,offset,start,duration,route]):'';
    const stop=Math.floor(start/.02);
    if(key&&cache.has(key)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      ({peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation,frontCapMs,rearCapMs,frontNegMs,rearNegMs,reserveCost,errors}=resume(sim,nav,events,cache.get(key)));
    }
    while(ticks<(deployed?2250:650)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      if(key&&ticks===stop&&!cache.has(key))
        cache.set(key,checkpoint(sim,nav,events,{peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation,frontCapMs,rearCapMs,frontNegMs,rearNegMs,reserveCost,errors}));
      const x0=sim.d.qpos[0];
      const command=speed+(end-speed)*Math.min(1,Math.max(0,(ticks*.02-start)/duration));
      if(entry!=null&&finish==null){sumCmd+=command;countCmd++}
      nav.step(sim,{speed:command});
      gain=Math.max(gain,nav.grip.gain||0);
      if(entry!=null&&finish==null){
        if(nav.grip.queue[2]>=4.99)frontCapMs+=20;
        if(nav.grip.queue[5]>=4.99)rearCapMs+=20;
        if(nav.grip.queue[2]<=-4.99)frontNegMs+=20;
        if(nav.grip.queue[5]<=-4.99)rearNegMs+=20;
        for(const j of [2,5])reserveCost+=Math.max(0,Math.abs(nav.grip.queue[j])-3.5)**2;
        errors.push(Math.abs(sim.d.qvel[0]-command));
        sumErr+=(sim.d.qvel[0]-command)**2;
        if(prevLoad!=null)variation+=Math.abs(nav.grip.share-prevLoad);
        prevLoad=nav.grip.share;
      }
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
    errors.sort((a,b)=>a-b);
    const q=(errors.length-1)*.95;
    const p95=countCmd?round(errors[Math.floor(q)]*(1-(q%1))+errors[Math.ceil(q)]*(q%1)):null;
    return {...(mode==='remaining'?{entryFeatures:nav.grip.marginEntry}:{}),stages,frontCapMs,rearCapMs,frontNegMs,rearNegMs,p95,reserveCost:round(reserveCost),
      rmse:countCmd?round(Math.sqrt(sumErr/countCmd)):null,loadTV:round(variation),
      shift:nav.grip.shift||0,gain:round(gain),
      air:events.map(row=>[row[0].maxAir,row[2].maxAir]),
      edgeNs:events.map(row=>[round(row[0].upward),round(row[2].upward)]),
      passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),
      speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}

const old=JSON.parse(readFileSync(new URL('./results/grip_axle_web/paired.json',import.meta.url)));
const plans=['braking','confirm','jointFresh','reserveFresh','axleFresh'];
const ramps=[...old.braking.rows,...old.confirm.rows,...old.jointFresh.rows,...old.reserveFresh.rows,...old.fresh.rows];
const missed=ramps.filter(r=>!r.axle.passed);
assert.equal(missed.length,3);
const guarded=ramps.filter(r=>r.axle.passed&&!r.reserve.passed);
const safe=ramps.filter(r=>r.axle.passed&&r.reserve.passed);
const weak=safe.filter(r=>r.axle.active<4).sort((a,b)=>b.axle.rmse-a.axle.rmse);
const seed=Number(process.argv[5]);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const avg=a=>a.length?sum(a)/a.length:null;
const dims=[.012,.022,.32,.012,.022,.32,.019,.036,.036,.019,.036,.036,.80,.80,.36,.36,.25,.25];
const score=r=>!r.passed?-79:r.active*6+11*(r.active===4)-.022*r.upwardNs-.13*r.peak-5*(!r.speedOK)
   -195*r.rmse-56*r.p95-.50*r.reserveCost-.026*(r.frontCapMs+r.frontNegMs+r.rearCapMs+r.rearNegMs);
// Compact search rows, also consumed by the three-way selector.
// [0..5] outcome, impulse, pitch, speed, speed in band, return.
// [6..13] RMSE, load TV, positive F/R, negative F/R, P95, headroom cost.
const describe=r=>[r.passed?r.active:-1,r.upwardNs,r.peak,r.actual,r.speedOK,score(r),r.rmse,r.loadTV,r.frontCapMs,r.rearCapMs,r.frontNegMs,r.rearNegMs,r.p95,r.reserveCost];
const policy=()=>JSON.parse(readFileSync(new URL('./results/grip_margin_web/policy.json',import.meta.url)));
function exact(previous,actual){
 for(const k of ['passed','actual','active','upwardNs','peak','ticks','activeNs','state','speedOK','frontCapMs','rearCapMs','rmse','loadTV'])
    assert.equal(actual[k],previous[k],k);
}
if(mode==='cache'){
 for(const c of missed){
  const w={margin:dims.map(x=>0)};
  const a=run(c,w),b=run(c,w);
  console.log(a.ticks,b.ticks,a.peak,b.peak,a.upwardNs,b.upwardNs);
  exact(c.axle,a);
  assert.deepEqual(a,b);
 }
}
if(mode==='train'){
 const rows=[];
 let mean=dims.map((_,i)=>i>=16?.37:i===12||i===13?.90:0),sd=dims.map(d=>seed===3?d*.38:seed===2?d*.68:d);
 for(let epoch=0;epoch<10;epoch++){
  const batch=[];
  const cases=[...missed,guarded[(seed*3+epoch)%guarded.length],weak[(seed*7+epoch*9)%weak.length]];
  for(let i=0;i<13;i++){
    const margin=mean.map((v,j)=>Math.min(dims[j]*2.6,Math.max(-dims[j]*2.6,v+normal()*sd[j])));
    const stats=[];
    for(const c of cases){
      const r=run(c,{margin});
      stats.push(describe(r));
      if(!r.passed&&stats.length<4)break;
    }
    const scores=stats.map(s=>s[5]);
    const fitness=avg(scores)+.22*Math.min(...scores)+(scores.length===5?0:-18);
    batch.push({margin,fitness,stats});
  }
  batch.sort((a,b)=>b.fitness-a.fitness);
  const elite=batch.slice(0,4);
  mean=mean.map((v,j)=>.29*v+.71*avg(elite.map(e=>e.margin[j])));
  sd=sd.map((v,j)=>Math.max(.16*dims[j],.35*v+.65*Math.sqrt(avg(elite.map(e=>(e.margin[j]-mean[j])**2)))));
  rows.push(...batch);
  console.log(seed,epoch,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats));
  write('train'+seed+'.json',{seed,rows});
 }
}
// Declared before the search. Only pair/ablate evaluate the new curves,
// once the policy has been selected and rebuilt into the local site.
const NEW=9753209;
function trials(){
 const sets={};
 for(const [group,data] of Object.entries(old))if(data.rows){
  const k=group==='fresh'?'axleFresh':group;
  sets[k]=data.rows.map(({reserve,axle,...settings})=>settings);
 }
 // Four surfaces share each random command. Independent confirmation never
 // enters optimization or screening.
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
const groups=trials();
const legacy=k=>old[k==='axleFresh'?'fresh':k];
const eligible=Object.entries(groups).flatMap(([g,rows])=>rows.map((c,i)=>({g,i,c})));

const summarize=stats=>{
 const passed=stats.filter(r=>r[0]>=0),n=stats.length;
 return {n,losses:n-passed.length,active:sum(passed.map(r=>r[0])),full:passed.filter(r=>r[0]===4).length,
   frontNegMs:round(avg(passed.map(r=>r[10]))),rearNegMs:round(avg(passed.map(r=>r[11]))),
   p95:round(avg(passed.map(r=>r[12]))),reserveCost:round(avg(passed.map(r=>r[13]))),
   support:round(avg(passed.map(r=>r[1]))),speed:passed.filter(r=>r[4]).length,quality:round(avg(passed.map(r=>r[5]))),
   frontCapMs:round(avg(passed.map(r=>r[8]))),rearCapMs:round(avg(passed.map(r=>r[9]))),rmse:round(avg(passed.map(r=>r[6]))),tv:round(avg(passed.map(r=>r[7])))};
};
const extra=old.changes.rows.filter(c=>c.end<c.speed);
const hardOrder=missed;
const guard=[...extra,...guarded,...weak.slice(0,8)];
const hold=safe.filter((r,i)=>i%9===0&&!guard.includes(r));
const rest=safe.filter(r=>!guard.includes(r)&&!hold.includes(r));
assert.equal(new Set([...hardOrder,...guard,...hold,...rest]).size,536);
const ranker=(a,b)=>(a.losses-b.losses)||(b.n-a.n)||b.quality-a.quality;
const test=(cases,weights,tolerance)=>{
 const stats=[];
 for(const c of cases){
   stats.push(describe(run(c,weights)));
   if(stats.filter(t=>t[0]<0).length>tolerance)break;
 }
 return {stats,...summarize(stats)};
};
const label=r=>[r.seed,r.i,r.n,r.losses,r.active,r.support,r.rmse,r.tv,r.frontCapMs,r.rearCapMs,r.quality].join(' ');
if(mode==='rank'){
 const selected=[];
 const proposals=read('train'+seed).rows.map((r,i)=>({...r,i})).sort((a,b)=>b.fitness-a.fitness);
 for(const {margin,i} of proposals.slice(0,14)){
   const row={i,seed,margin,...test(hardOrder,{margin},0)};
   selected.push(row);
   console.log(label(row));
   write('rank'+seed+'.json',selected);
 }
}
const rounded=xs=>xs.length?round(avg(xs)):null;
// Use the full denominator for success and active counts. Continuous values
// average successful runs only. compare() also reports paired successes and
// the contact impulse over exactly the same successful, active risers.
function groupSummary(rows,key){
 const ok=rows.filter(r=>r[key].passed).map(r=>r[key]);
 const active=sum(ok.map(r=>r.active));
 return {n:rows.length,passed:ok.length,speedOK:ok.filter(r=>r.speedOK).length,active,
   allActive:ok.filter(r=>r.active===4).length,upwardNs:rounded(ok.map(r=>r.upwardNs)),
   frontNegMs:rounded(ok.map(r=>r.frontNegMs)),rearNegMs:rounded(ok.map(r=>r.rearNegMs)),p95:rounded(ok.map(r=>r.p95)),reserveCost:rounded(ok.map(r=>r.reserveCost)),
   frontCapMs:rounded(ok.map(r=>r.frontCapMs)),rearCapMs:rounded(ok.map(r=>r.rearCapMs)),rmse:rounded(ok.map(r=>r.rmse)),loadTV:rounded(ok.map(r=>r.loadTV)),activeNs:active?round(sum(ok.map(r=>r.activeNs))/active):null,peak:rounded(ok.map(r=>r.peak))};
}
function compare(rows,names=['axle','margin']){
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
const priority=t=>t.g==='fresh'?2:plans.includes(t.g)?1:0;
if(mode==='pair'){
 const [part,total]=process.argv[5].split('/').map(Number);
 const ordered=eligible.slice().sort((a,b)=>priority(b)-priority(a));
 const choices=ordered.filter((r,i)=>i%total===part);
 const rows=[];
 assert.deepEqual(params.gripMargin,policy());
 assert.deepEqual(params.gripAxle,JSON.parse(readFileSync(new URL('./results/grip_axle_web/policy.json',import.meta.url))));
 for(const {g,i,c} of choices){
   const axle=run(c,undefined);
   if(g!=='fresh')exact(legacy(g).rows[i].axle,axle);
   const margin=run(c,params.gripMargin);
   if(!(c.speed>c.end))exact(axle,margin);
   rows.push({g,i,trial:{...c,axle,margin}});
   console.log(g,i,axle.state,margin.state,axle.active,margin.active,axle.upwardNs,margin.upwardNs);
 }
 write('pair'+part+'.json',rows);
}
if(mode==='merge'){

 const result={},all=Array.from({length:seed},(_,i)=>read('pair'+i)).flat();
 assert.equal(all.length,eligible.length);
 for(const [k,scenarios] of Object.entries(groups)){
   const rows=scenarios.map((c,j)=>{
      const {axle,margin,...setting}=all.find(({g,i})=>g===k&&i===j).trial;
      assert.deepEqual(setting,c);
      if(k==='fresh')return {...c,axle,margin};
      exact(legacy(k).rows[j].axle,axle);
      if(!(c.speed>c.end))assert.deepEqual(margin,axle);
      return {...c,axle,margin};
   });
   result[k]={rows,stats:compare(rows)};
   console.log(k,JSON.stringify(result[k].stats));
 }
 const historical=plans.flatMap(g=>result[g].rows);
 const bySurface=rows=>Object.fromEntries(['dry','low','smooth','patch'].map(name=>
    [name,compare(rows.filter(c=>(c.mu==null?'dry':typeof c.mu==='number'?'low':c.mu)===name))]));
 result.bySurface={historical:bySurface(historical),fresh:bySurface(result.fresh.rows)};
 result.archive=compare(Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>result[g].rows));
 const cases=historical.filter(c=>!c.axle.passed);
 assert.equal(cases.length,3);
 result.historical=compare(historical);
 result.missed=compare(cases);
 result.seed=NEW;
 write('paired.json',result);
}
if(mode==='smoke'){
 const paired=read('paired');
 assert.equal(paired.missed.margin.n,3);
 assert.equal(paired.missed.margin.passed,3);
 assert.deepEqual(params.gripMargin,policy());
 for(const r of [...plans.flatMap(g=>paired[g].rows).filter(r=>!r.axle.passed),
                 paired.surface.rows[0],paired.changes.rows[1],...paired.fresh.rows.slice(0,4)]){
   assert.deepEqual(run(r,params.gripMargin),r.margin);
   assert.deepEqual(run(r,undefined),r.axle);
 }
 for(const {g,i,c} of eligible){
   const {axle,margin,...setting}=paired[g].rows[i];
   assert.deepEqual(setting,c);
   if(g!=='fresh')exact(legacy(g).rows[i].axle,axle);
   if(!(c.speed>c.end))assert.deepEqual(axle,margin);
 }
 for(const g of Object.keys(groups))assert.deepEqual(compare(paired[g].rows),paired[g].stats);
 const archive=Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>paired[g].rows);
 assert.deepEqual(compare(archive),paired.archive);
 // Verify the selected candidate's cached screening against clean rollouts,
 // including axle-load variation and sampled velocity errors.
 const clean=[...hardOrder,...guard,...hold,...rest].map(({reserve,axle,...c})=>{
    const row=archive.find(({axle,margin,...settings})=>JSON.stringify(c)===JSON.stringify(settings));
    assert.ok(row);
    return describe(row.margin);
 });
 const archiveFit=read('training');
 assert.deepEqual(archiveFit.policy,policy());
 assert.deepEqual(summarize(clean),archiveFit.chosen);
 assert.equal(paired.seed,NEW);
 assert.equal(paired.archive.margin.n,816);
 const history=plans.flatMap(g=>paired[g].rows);
 assert.deepEqual(compare(history),paired.historical);
 assert.deepEqual(compare(history.filter(c=>!c.axle.passed)),paired.missed);
 assert.equal(paired.fresh.rows.length,128);
 const ablation=read('ablation');
 for(const [rows,k] of [[ablation.rows.slice(0,3),'historical'],[ablation.rows.slice(3),'fresh']])
    assert.deepEqual(compare(rows,['axle','allocation','attitude','margin']),ablation[k]);
 const reference=[...history.filter(c=>!c.axle.passed),
   ...paired.fresh.rows.filter((r,i)=>Math.floor(i/4)%2===0)];
 assert.equal(ablation.rows.length,reference.length);
 for(const k of ['axle','margin'])
   assert.deepEqual(ablation.rows.map(r=>r[k]),reference.map(r=>r[k]));
 const trial=paired.fresh.rows[0],testModel=new Margin({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,
   ...params.gripWide,...params.gripJoint,...params.gripReserve,...params.gripAxle,...params.gripMargin});
 testModel.pitchRisk=1;
 testModel.distribution=.4;
 testModel.marginEntry=[1];
 testModel.marginChoice=2;
 testModel.reset();
 assert.deepEqual([testModel.pitchRisk,testModel.distribution,testModel.marginEntry,testModel.marginChoice],[0,0,null,0]);
 assert.throws(()=>new Margin({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,
   ...params.gripJoint,...params.gripReserve,...params.gripAxle,margin:[1]}));
 for(const tag of ['frontCapMs','frontNegMs','rearCapMs','rearNegMs']){
   assert.ok(trial.margin[tag]>=0);
   for(const row of [...archive,...paired.fresh.rows]){
     for(const policy of [row.axle,row.margin]){
       assert.equal(policy[tag]%20,0);
       assert.ok(policy[tag]<=policy.ticks*20);
     }
   }
 }
 // Isolate the signed redistribution from the underlying controller.
 // The live Navigator evaluations above use the unmodified implementation.
 const base=Object.getPrototypeOf(Margin.prototype),original=base.step;
 try{
   const filter=new Margin({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,
     ...params.gripJoint,...params.gripReserve,...params.gripAxle,margin:dims.map((_,i)=>i>=16?.4:0)});
   const obs={body:[.5,0,0,0,0],speed:.5},surface={x:0,faces:[{x:.32,n:2,h:.08}]};
   for(const axis of [2,5])for(const sign of [-1,1]){
     const a=[0,0,0,0,0,0];
     a[axis]=5*sign;
     base.step=()=>a;
     filter.reset();
     filter.braking=1;
     const u=filter.step(obs,surface,a,[.5,.5],[100,100,100,100]);
     assert.ok(sign*u[axis]<5&&sign*u[7-axis]>0);
     assert.equal(u[2]+u[5],5*sign);
     a[7-axis]=5*sign;
     assert.deepEqual(filter.step(obs,surface,a,[.5,.5],[100,100,100,100]),a);
     filter.braking=0;
     assert.equal(filter.step(obs,surface,a,[.5,.5],[100,100,100,100]),a);
   }
 }finally{base.step=original}
 console.log('PASS margin archive, active contacts, ramp definitions and deployed policy');
}
const ids=[1,2,3];
const refined=s=>read('rank'+s).filter(t=>!t.losses).sort(ranker).slice(0,4);
if(mode==='cross'){
 const selected=[];
 for(const c of refined(seed)){
   const val=test(guard,c,3);
   const x={seed,i:c.i,hard:c.stats,margin:c.margin,...val};
   selected.push(x);
   console.log(label(x));
   write('cross'+seed+'.json',selected);
 }
 if(!selected.length)write('cross'+seed+'.json',[]);
}
const candidates=s=>read('cross'+s).filter(z=>z.n===guard.length)
    .map(z=>({...z,...summarize([...z.hard,...z.stats])})).sort(ranker).slice(0,2);
if(mode==='hold'){
 const selected=[];
 for(const c of candidates(seed)){
   const val=test(hold,c,5);
   const x={seed,i:c.i,hard:c.hard,guard:c.stats,margin:c.margin,...val};
   selected.push(x);
   console.log(label(x));
   write('hold'+seed+'.json',selected);
 }
 if(!selected.length)write('hold'+seed+'.json',[]);
}
const winners=()=>ids.flatMap(s=>read('hold'+s)).filter(c=>c.n===hold.length)
    .map(c=>({seed:c.seed,i:c.i,margin:c.margin,...summarize([...c.hard,...c.guard,...c.stats])}));
const utility=r=>(r.active*7+r.full*12)/r.n-r.support*.019-r.rmse*210-r.p95*55
   -.035*(r.frontCapMs+r.rearCapMs+r.frontNegMs+r.rearNegMs)-r.reserveCost*.31-r.losses*5-(r.n-r.speed)*.26;
const ranked=()=>winners().filter(r=>r.losses<=4).sort((a,b)=>utility(b)-utility(a));
const remainingTargets=()=>{
 const targets=ranked(),first=targets[0];
 const alternatives=targets.filter(c=>c.seed!==first.seed);
 const second=alternatives.find(c=>read('hold'+c.seed).find(t=>t.i===c.i).hard.every(v=>v[0]===4))
   ??alternatives[0]??targets[1];
 return [{seed:0,i:-1,margin:dims.map(()=>0)},first,second];
};
if(mode==='remaining'){
 const choice=remainingTargets()[seed];
 assert.ok(choice);
 const {i,margin}=choice,stats=[],x=[];
 for(const c of [...hardOrder,...guard,...hold,...rest]){
   const r=run(c,{margin});
   if(!seed)exact(c.axle,r);
   stats.push(describe(r));x.push(r.entryFeatures);
   if(stats.length%48===0)console.log(seed,i,stats.length,summarize(stats).losses);
 }
 write('remaining'+seed+'.json',{seed:choice.seed,i,margin,stats,x,...summarize(stats)});
 console.log('Full audit',seed,choice.seed,i,JSON.stringify(summarize(stats)));
}
// Offline policy selection at the first nonzero correction. Each training
// observation has complete returns for no action and both learned responses.
const observed=['error','velocity','pitch','gyro','tilt','load','risk','frontSlip',
                'rearSlip','braking','frontDrive','rearDrive','frontGate','rearGate','share','currentError'];
const value=(old,r)=>{
 if(old[0]<0)return r[0]<0?0:280+5*(r[0]===4);
 if(r[0]<0)return -310;
 const merit=v=>3*v[0]+6*(v[0]===4)-190*v[6]-55*v[12]-.015*v[1]-.11*v[2]-4*(!v[4])
                -.3*v[13]-.02*(v[8]+v[9]+v[10]+v[11]);
 return merit(r)-merit(old);
};
function fitSelector(actions){
 const x=actions[0].x;
 for(const a of actions)assert.deepEqual(x,a.x);
 const valid=x.flatMap((p,i)=>p?[i]:[]);
 const cost=actions.map(a=>a.stats.map((r,i)=>value(actions[0].stats[i],r)));
 const cuts=[];
 for(let feature=0;feature<observed.length;feature++){
  const z=valid.map(j=>x[j][feature]).sort((a,b)=>a-b);
  for(const cut of new Set(Array.from({length:9},(_,k)=>z[Math.floor(z.length*(k+1)/10)]))){
   cuts.push({feature,cut,mask:Uint8Array.from(x,v=>v&&v[feature]<=cut?1:0)});
  }
 }
 const min=12,complexity=12;
 const leaf=(a,b,n)=>({score:Math.max(0,a,b),tree:{mode:a<=0&&b<=0?0:a>=b?1:2,n}});
 function solve(rows,d){
  let u=0,v=0;
  for(const j of rows){u+=cost[1][j];v+=cost[2][j]}
  let win=leaf(u,v,rows.length);
  if(!d||rows.length<2*min)return win;
  for(const {feature,cut,mask} of cuts){
   let left,right;
   if(d===1){
    let a=0,b=0,n=0;
    for(const j of rows)if(mask[j]){a+=cost[1][j];b+=cost[2][j];n++}
    if(n<min||rows.length-n<min)continue;
    if(Math.max(0,a,b)+Math.max(0,u-a,v-b)-complexity<=win.score+1e-7)continue;
    left=leaf(a,b,n);right=leaf(u-a,v-b,rows.length-n);
   }else{
    const l=[],r=[];
    for(const j of rows)(mask[j]?l:r).push(j);
    if(l.length<min||r.length<min)continue;
    left=solve(l,d-1);right=solve(r,d-1);
   }
   const score=left.score+right.score-complexity;
   if(score>win.score+1e-7)win={score,tree:{feature,cut,left:left.tree,right:right.tree}};
  }
  return win;
 }
 const alternatives=[1,2,3].map(depth=>{
   const {score,tree}=solve(valid,depth),usage=[0,0,0];
   const selected=x.map((p,i)=>{
     let t=tree;
     while(p&&t.mode==null)t=p[t.feature]<=t.cut?t.left:t.right;
     const m=p?t.mode:0;
     usage[m]++;
     return actions[m].stats[i];
   });
   const fixed=selected.slice(0,3).filter(v=>v[0]>=0).length;
   const failures=selected.flatMap((v,i)=>v[0]<0?[i]:[]);
   return {depth,score:round(score),fixed,failures,usage,tree,metrics:summarize(selected)};
 });
 const best=alternatives.reduce((a,b)=>a.score>=b.score?a:b);
 return {observed,min,complexity,alternatives,best};
}
if(mode==='freeze'){
 const actions=remainingTargets().map((t,j)=>{
   const result=read('remaining'+j);
   assert.deepEqual(t.margin,result.margin);
   assert.equal(result.n,536);
   return result;
 });
 const finalists=actions.map(({x,stats,...r})=>r);
 const {observed:features,min,complexity,alternatives,best}=fitSelector(actions);
 const chosen=best.metrics;
 const policy={margin:actions[1].margin,marginAlt:actions[2].margin,marginTree:best.tree};
 console.log('Screening',finalists.map(r=>label(r)),JSON.stringify(best));
 const training=ids.map(s=>{
    const epochs=[],rows=read('train'+s).rows;
    assert.equal(rows.length,130);
    for(let e=0;e<10;e++){
       const batch=rows.slice(e*13,(e+1)*13);
       epochs.push({epoch:e,episodes:sum(batch.map(c=>c.stats.length)),
          best:round(batch[0].fitness),elite:rounded(batch.slice(0,4).map(c=>c.fitness)),
          stoppedEarly:batch.filter(r=>r.stats.length<5).length});
    }
    return {seed:s,episodes:sum(epochs.map(e=>e.episodes)),epochs};
 });
 const screening={};
 for(const method of ['rank','cross','hold']){
   screening[method]=ids.flatMap(s=>read(method+s)).map(({margin,guard,hard,stats,...rest})=>rest);
 }

 screening.remaining=finalists.map(({margin,...r})=>r);
 const archive={training,screening,finalists,chosen,
    screeningSizes:{hard:hardOrder.length,guard:guard.length,hold:hold.length,remaining:rest.length},
    proposalEpisodes:sum(training.map(t=>t.episodes)),screeningEpisodes:sum(Object.values(screening).flat().map(c=>c.n)),
    proposalsPerEpoch:13,eliteCount:4,features,min,complexity,alternatives,policy};
 write('training.json',archive);
 write('policy.json',policy);
 console.log('Selected',chosen,'training',archive.proposalEpisodes,'screening',archive.screeningEpisodes);
}
// Keep the selector fixed. Remove the signed redistribution or the new
// leg and wheel attitude coupling on all failures and 16 unseen ramps,
// retaining the four surfaces together.
const ablationSample=()=>[...missed,...groups.fresh.filter((r,i)=>Math.floor(i/4)%2===0)];
if(mode==='ablate'){
 const name=process.argv[5];
 const remove={allocation:[16,17],attitude:[6,7,8,9,10,11,14,15]}[name];
 assert.ok(remove);
 const weights=policy();
 for(const k of ['margin','marginAlt'])weights[k]=weights[k].map((x,i)=>remove.includes(i)?0:x);
 const results=[];
 for(const c of ablationSample()){
   const r=run(c,weights);
   results.push(r);
   console.log(name,results.length,r.state,r.active,r.upwardNs);
 }
 write(name+'.json',results);
}
if(mode==='contrast'){
 const p=read('paired'),allocation=read('allocation'),attitude=read('attitude');
 const results=[...plans.flatMap(g=>p[g].rows).filter(r=>!r.axle.passed),
   ...p.fresh.rows.filter((r,i)=>Math.floor(i/4)%2===0)];
 assert.equal(allocation.length,results.length);
 assert.equal(attitude.length,results.length);
 const rows=results.map(({axle,margin},i)=>({axle,allocation:allocation[i],attitude:attitude[i],margin}));
 const names=['axle','allocation','attitude','margin'];
 write('ablation.json',{selection:'3 failures, 16 new curves at even indices on all four surfaces',
   removed:{allocation:[16,17],attitude:[6,7,8,9,10,11,14,15]},
   historical:compare(rows.slice(0,3),names),fresh:compare(rows.slice(3),names),rows});
}
