// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Axle} from './grip_online.js';

const [dir,mode='smoke',out='d1_mac/results/grip_axle_web']=process.argv.slice(2);
const stages=['cache','train','rank','cross','hold','freeze','baseline','pair','merge','ablate','contrast','smoke'];
assert.ok(dir&&stages.includes(mode),'Expected a site directory and a stage from GRIP_AXLE_WEB.md');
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
  const {axleControl,...grip}=nav.grip;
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
  const deployed=['pair','baseline','smoke','ablate'].includes(mode);
  const nav=new Navigator({...params,gripMargin:undefined,gripAxle:deployed?weights:undefined});
  if(weights&&!deployed)
    nav.grip=new Axle({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,...params.gripJoint,...params.gripReserve,...weights});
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
    const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
    const key=!deployed&&end<speed?JSON.stringify([speed,end,mu,low,high,offset,start,duration,route]):'';
    const stop=Math.floor(start/.02);
    if(key&&cache.has(key)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      ({peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation,frontCapMs,rearCapMs}=resume(sim,nav,events,cache.get(key)));
    }
    while(ticks<(deployed?2250:650)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      if(key&&ticks===stop&&!cache.has(key))
        cache.set(key,checkpoint(sim,nav,events,{peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation,frontCapMs,rearCapMs}));
      const x0=sim.d.qpos[0];
      const command=speed+(end-speed)*Math.min(1,Math.max(0,(ticks*.02-start)/duration));
      if(entry!=null&&finish==null){sumCmd+=command;countCmd++}
      nav.step(sim,{speed:command});
      gain=Math.max(gain,nav.grip.gain||0);
      if(entry!=null&&finish==null){
        if(nav.grip.queue[2]>=4.99)frontCapMs+=20;
        if(nav.grip.queue[5]>=4.99)rearCapMs+=20;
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
    return {stages,frontCapMs,rearCapMs,
      rmse:countCmd?round(Math.sqrt(sumErr/countCmd)):null,loadTV:round(variation),
      shift:nav.grip.shift||0,gain:round(gain),
      air:events.map(row=>[row[0].maxAir,row[2].maxAir]),
      edgeNs:events.map(row=>[round(row[0].upward),round(row[2].upward)]),
      passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),
      speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}

const old=JSON.parse(readFileSync(new URL('./results/grip_reserve_web/paired.json',import.meta.url)));
const ramps=[...old.braking.rows,...old.confirm.rows,...old.jointFresh.rows,...old.fresh.rows];
const missed=ramps.filter(r=>!r.reserve.passed);
assert.equal(missed.length,13);
const guarded=ramps.filter(r=>r.reserve.passed&&!r.joint.passed);
const safe=ramps.filter(r=>r.reserve.passed&&r.joint.passed);
const seed=Number(process.argv[5]);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const avg=a=>a.length?sum(a)/a.length:null;
const dims=[.026,.047,.54,.026,.047,.54,.026,.05,1.4,.026,.05,1.4,.42,.75,.85,.75];
const score=r=>!r.passed?-66:r.active*10-.044*r.upwardNs-.22*r.peak-8*(!r.speedOK)
   -53*r.rmse-.12*r.loadTV-.032*r.frontCapMs-.009*r.rearCapMs;
const describe=r=>[r.passed?r.active:-1,r.upwardNs,r.peak,r.actual,r.speedOK,score(r),r.rmse,r.loadTV,r.frontCapMs,r.rearCapMs];
const policy=()=>JSON.parse(readFileSync(new URL('./results/grip_axle_web/policy.json',import.meta.url)));
function exact(previous,actual){
 for(const k of ['passed','actual','active','upwardNs','peak','ticks','activeNs','state','speedOK'])
    assert.equal(actual[k],previous[k],k);
}
if(mode==='cache'){
 for(const c of missed){
  const w={axle:dims.map(x=>0)};
  const a=run(c,w),b=run(c,w);
  console.log(a.ticks,b.ticks,a.peak,b.peak,a.upwardNs,b.upwardNs);
  exact(c.reserve,a);
  assert.deepEqual(a,b);
 }
}
if(mode==='train'){
 const rows=[];
 let mean=dims.map((_,i)=>i===12?.45:i===8||i===11?.65:0),sd=dims.map(d=>seed===3?d*.44:seed===2?d*.75:d);
 for(let epoch=0;epoch<10;epoch++){
  const batch=[];
  const cases=[missed[(epoch*3+seed)%13],missed[(epoch*3+seed+4)%13],missed[(epoch*3+seed+8)%13],
               guarded[(seed*3+epoch)%guarded.length],safe[(seed*47+epoch*17)%safe.length]];
  for(let i=0;i<13;i++){
    const axle=mean.map((v,j)=>Math.min(dims[j]*2.6,Math.max(-dims[j]*2.6,v+normal()*sd[j])));
    const stats=[];
    for(const c of cases){
      const r=run(c,{axle});
      stats.push(describe(r));
      if(!r.passed&&stats.length<4)break;
    }
    const scores=stats.map(s=>s[5]);
    const fitness=avg(scores)+.22*Math.min(...scores)+(scores.length===5?0:-18);
    batch.push({axle,fitness,stats});
  }
  batch.sort((a,b)=>b.fitness-a.fitness);
  const elite=batch.slice(0,4);
  mean=mean.map((v,j)=>.29*v+.71*avg(elite.map(e=>e.axle[j])));
  sd=sd.map((v,j)=>Math.max(.16*dims[j],.35*v+.65*Math.sqrt(avg(elite.map(e=>(e.axle[j]-mean[j])**2)))));
  rows.push(...batch);
  console.log(seed,epoch,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats));
  write('train'+seed+'.json',{seed,rows});
 }
}
// Declared before the search. Only pair/ablate evaluate the new curves,
// once the policy has been selected and rebuilt into the local site.
const NEW=8372903;
function trials(){
 const sets={};
 for(const [group,data] of Object.entries(old))if(data.rows){
  const k=group==='fresh'?'reserveFresh':group;
  sets[k]=data.rows.map(({joint,reserve,...settings})=>settings);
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
const legacy=k=>old[k==='reserveFresh'?'fresh':k];
const eligible=Object.entries(groups).flatMap(([g,rows])=>rows.map((c,i)=>({g,i,c})));
const priorKey=({g,i})=>[g,i].join('/');
const plans=['braking','confirm','jointFresh','reserveFresh'];
if(mode==='baseline'){
 const rows=[];
 for(const {g,i,c} of eligible.filter(o=>o.g!=='fresh')){
   const reserve=run(c,undefined);
   exact(legacy(g).rows[i].reserve,reserve);
   rows.push({g,i,c,reserve});
   if(!(rows.length%20))console.log('Baseline',rows.length);
 }
 write('baseline.json',rows);
}
const summarize=stats=>{
 const passed=stats.filter(r=>r[0]>=0),n=stats.length;
 return {n,losses:n-passed.length,active:sum(passed.map(r=>r[0])),
   support:round(avg(passed.map(r=>r[1]))),speed:passed.filter(r=>r[4]).length,quality:round(avg(passed.map(r=>r[5]))),
   frontCapMs:round(avg(passed.map(r=>r[8]))),rearCapMs:round(avg(passed.map(r=>r[9]))),rmse:round(avg(passed.map(r=>r[6]))),tv:round(avg(passed.map(r=>r[7])))};
};
const extra=old.changes.rows.filter(c=>c.end<c.speed);
const hardOrder=[6,11,3,1,7,8,10,4,0,2,5,9,12].map(i=>missed[i]);
const guard=[...extra,...guarded];
const hold=safe.filter((_,i)=>i%6===0);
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
 for(const {axle,i} of proposals.slice(0,22)){
   const row={i,seed,axle,...test(hardOrder,{axle},0)};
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
   frontCapMs:rounded(ok.map(r=>r.frontCapMs)),rearCapMs:rounded(ok.map(r=>r.rearCapMs)),rmse:rounded(ok.map(r=>r.rmse)),loadTV:rounded(ok.map(r=>r.loadTV)),activeNs:active?round(sum(ok.map(r=>r.activeNs))/active):null,peak:rounded(ok.map(r=>r.peak))};
}
function compare(rows,names=['reserve','axle']){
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
 assert.deepEqual(params.gripAxle,policy());
 assert.deepEqual(params.gripReserve,JSON.parse(readFileSync(new URL('./results/grip_reserve_web/policy.json',import.meta.url))));
 for(const {g,i,c} of choices){
   const reserve=g==='fresh'?run(c,undefined):legacy(g).rows[i].reserve;
   const axle=run(c,params.gripAxle);
   if(!(c.speed>c.end))exact(reserve,axle);
   rows.push({g,i,trial:{...c,reserve,axle}});
   console.log(g,i,reserve.state,axle.state,reserve.active,axle.active,reserve.upwardNs,axle.upwardNs);
 }
 write('pair'+part+'.json',rows);
}
if(mode==='merge'){
 const baseline=new Map(read('baseline').map(t=>[priorKey(t),t]));
 const result={},all=Array.from({length:seed},(_,i)=>read('pair'+i)).flat();
 assert.equal(all.length,eligible.length);
 for(const [k,scenarios] of Object.entries(groups)){
   const rows=scenarios.map((c,j)=>{
      const {reserve,axle,...setting}=all.find(({g,i})=>g===k&&i===j).trial;
      assert.deepEqual(setting,c);
      if(k==='fresh')return {...c,reserve,axle};
      const ref=baseline.get(priorKey({g:k,i:j}));
      assert.deepEqual(c,ref.c);
      exact(reserve,ref.reserve);
      if(!(c.speed>c.end))assert.deepEqual(axle,ref.reserve);
      return {...c,reserve:ref.reserve,axle};
   });
   result[k]={rows,stats:compare(rows)};
   console.log(k,JSON.stringify(result[k].stats));
 }
 const historical=plans.flatMap(g=>result[g].rows);
 const bySurface=rows=>Object.fromEntries(['dry','low','smooth','patch'].map(name=>
    [name,compare(rows.filter(c=>(c.mu==null?'dry':typeof c.mu==='number'?'low':c.mu)===name))]));
 result.bySurface={historical:bySurface(historical),fresh:bySurface(result.fresh.rows)};
 result.archive=compare(Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>result[g].rows));
 const cases=historical.filter(c=>!c.reserve.passed);
 assert.equal(cases.length,13);
 result.historical=compare(historical);
 result.missed=compare(cases);
 result.regressions=compare(cases.slice(0,7));
 result.seed=NEW;
 write('paired.json',result);
}
if(mode==='smoke'){
 const paired=read('paired');
 assert.equal(paired.missed.axle.n,13);
 assert.equal(paired.regressions.axle.passed,7);
 assert.deepEqual(params.gripAxle,policy());
 for(const r of [...plans.flatMap(g=>paired[g].rows).filter(r=>!r.reserve.passed),
                 paired.surface.rows[0],paired.changes.rows[1],...paired.fresh.rows.slice(0,4)]){
   assert.deepEqual(run(r,params.gripAxle),r.axle);
   assert.deepEqual(run(r,undefined),r.reserve);
 }
 for(const {g,i,c} of eligible){
   const {reserve,axle,...setting}=paired[g].rows[i];
   assert.deepEqual(setting,c);
   if(g!=='fresh')exact(legacy(g).rows[i].reserve,reserve);
   if(!(c.speed>c.end))assert.deepEqual(reserve,axle);
 }
 for(const g of Object.keys(groups))assert.deepEqual(compare(paired[g].rows),paired[g].stats);
 assert.deepEqual(read('training').axle,policy().axle);
 const archive=Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>paired[g].rows);
 assert.deepEqual(compare(archive),paired.archive);
 // Verify the selected candidate's cached screening against clean rollouts,
 // including axle-load variation and sampled velocity errors.
 const clean=[...hardOrder,...guard,...hold].map(({joint,reserve,...c})=>{
    const row=archive.find(({reserve,axle,...settings})=>JSON.stringify(c)===JSON.stringify(settings));
    assert.ok(row);
    return describe(row.axle);
 });
 const {seed:selectedSeed,i:selectedId,axle:weights,...selection}=read('training').chosen;
 assert.ok(read('training').finalists.some(t=>t.seed===selectedSeed&&t.i===selectedId));
 assert.deepEqual(weights,policy().axle);
 assert.deepEqual(summarize(clean),selection);
 assert.equal(paired.seed,NEW);
 assert.equal(paired.archive.axle.n,688);
 const history=plans.flatMap(g=>paired[g].rows);
 assert.deepEqual(compare(history),paired.historical);
 assert.deepEqual(compare(history.filter(c=>!c.reserve.passed)),paired.missed);
 assert.deepEqual(compare(history.filter(c=>!c.reserve.passed).slice(0,7)),paired.regressions);
 assert.equal(paired.fresh.rows.length,128);
 const ablation=read('ablation');
 for(const [rows,k] of [[ablation.rows.slice(0,13),'historical'],[ablation.rows.slice(13),'fresh']])
    assert.deepEqual(compare(rows,['reserve','allocation','attitude','axle']),ablation[k]);
 const reference=[...history.filter(c=>!c.reserve.passed),
   ...paired.fresh.rows.filter((r,i)=>Math.floor(i/4)%2===0)];
 assert.equal(ablation.rows.length,reference.length);
 for(const k of ['reserve','axle'])
   assert.deepEqual(ablation.rows.map(r=>r[k]),reference.map(r=>r[k]));
 const trial=paired.fresh.rows[0],testModel=new Axle({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,
   ...params.gripWide,...params.gripJoint,...params.gripReserve,...params.gripAxle});
 testModel.pitchRisk=1;
 testModel.distribution=.4;
 testModel.reset();
 assert.deepEqual([testModel.pitchRisk,testModel.distribution],[0,0]);
 assert.throws(()=>new Axle({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,
   ...params.gripJoint,...params.gripReserve,axle:[1]}));
 assert.ok(trial.axle.frontCapMs>=0&&trial.axle.rearCapMs>=0);
 console.log('PASS axle archive, active contacts, ramp definitions and deployed policy');
}
const ids=[1,2,3];
const refined=s=>read('rank'+s).filter(t=>!t.losses).sort(ranker).slice(0,5);
if(mode==='cross'){
 const selected=[];
 for(const c of refined(seed)){
   const val=test(guard,c,3);
   const x={seed,i:c.i,hard:c.stats,axle:c.axle,...val};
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
   const x={seed,i:c.i,hard:c.hard,guard:c.stats,axle:c.axle,...val};
   selected.push(x);
   console.log(label(x));
   write('hold'+seed+'.json',selected);
 }
 if(!selected.length)write('hold'+seed+'.json',[]);
}
const winners=()=>ids.flatMap(s=>read('hold'+s)).filter(c=>c.n===hold.length)
    .map(c=>({seed:c.seed,i:c.i,axle:c.axle,...summarize([...c.hard,...c.guard,...c.stats])}));
const utility=r=>r.active/r.n*14-r.support*.07-r.rmse*72-r.frontCapMs*.055
   -r.rearCapMs*.02-r.tv*.13-r.losses*1.2-(r.n-r.speed)*.18;
const ordered=()=>winners().filter(r=>r.losses<=4).sort((a,b)=>utility(b)-utility(a));
if(mode==='freeze'){
 const finalists=ordered();
 assert.ok(finalists.length>0);
 const chosen=finalists[0];
 console.log('Screening',finalists.map(r=>[label(r),round(utility(r))]));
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
   screening[method]=ids.flatMap(s=>read(method+s)).map(({axle,guard,hard,stats,...rest})=>rest);
 }

 const archive={training,screening,finalists,chosen,
    screeningSizes:{hard:hardOrder.length,guard:guard.length,hold:hold.length},
    proposalEpisodes:sum(training.map(t=>t.episodes)),screeningEpisodes:sum(Object.values(screening).flat().map(c=>c.n)),
    proposalsPerEpoch:13,eliteCount:4,axle:chosen.axle};
 write('training.json',archive);
 write('policy.json',{axle:chosen.axle});
 console.log('Selected',label(chosen),'training',archive.proposalEpisodes,'screening',archive.screeningEpisodes);
}
// Hold the trained controller fixed; remove only the new redistribution or
// pitch feedback. Evaluate all failed examples and 16 independent ramps,
// retaining the four surfaces together.
const ablationSample=()=>[...missed,...groups.fresh.filter((r,i)=>Math.floor(i/4)%2===0)];
if(mode==='ablate'){
 const name=process.argv[5];
 const remove={allocation:[12,13,14],attitude:[7,10,15]}[name];
 assert.ok(remove);
 const weights={axle:policy().axle.map((x,i)=>remove.includes(i)?0:x)};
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
 const results=[...plans.flatMap(g=>p[g].rows).filter(r=>!r.reserve.passed),
   ...p.fresh.rows.filter((r,i)=>Math.floor(i/4)%2===0)];
 assert.equal(allocation.length,results.length);
 assert.equal(attitude.length,results.length);
 const rows=results.map(({reserve,axle},i)=>({reserve,allocation:allocation[i],attitude:attitude[i],axle}));
 const names=['reserve','allocation','attitude','axle'];
 write('ablation.json',{selection:'13 failures, 16 new curves at even indices on all four surfaces',
   removed:{allocation:[12,13,14],attitude:[7,10,15]},
   historical:compare(rows.slice(0,13),names),fresh:compare(rows.slice(13),names),rows});
}
