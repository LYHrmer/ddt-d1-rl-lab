// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Reserve} from './grip_online.js';

const [dir,mode='smoke',out='d1_mac/results/grip_reserve_web']=process.argv.slice(2);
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
  const {reserve,...grip}=nav.grip;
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
  const deployed=['pair','alternate','altHard','baseline','smoke','confirm','ablate'].includes(mode);
  const nav=new Navigator({...params,gripAxle:undefined,gripReserve:deployed?weights:undefined});
  if(weights&&!deployed)
    nav.grip=new Reserve({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,...params.gripJoint,...weights});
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
    let gain=0,sumCmd=0,countCmd=0,sumErr=0,prevLoad=null,variation=0;
    const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
    const key=!deployed&&end<speed?JSON.stringify([speed,end,mu,low,high,offset,start,duration,route]):'';
    const stop=Math.floor(start/.02);
    if(key&&cache.has(key)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      ({peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation}=resume(sim,nav,events,cache.get(key)));
    }
    while(ticks<(deployed?2250:650)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      if(key&&ticks===stop&&!cache.has(key))
        cache.set(key,checkpoint(sim,nav,events,{peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation}));
      const x0=sim.d.qpos[0];
      const command=speed+(end-speed)*Math.min(1,Math.max(0,(ticks*.02-start)/duration));
      if(entry!=null&&finish==null){sumCmd+=command;countCmd++}
      nav.step(sim,{speed:command});
      gain=Math.max(gain,nav.grip.gain||0);
      if(entry!=null&&finish==null){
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
    return {stages,rmse:countCmd?round(Math.sqrt(sumErr/countCmd)):null,loadTV:round(variation),shift:nav.grip.shift||0,gain:round(gain),air:events.map(row=>[row[0].maxAir,row[2].maxAir]),edgeNs:events.map(row=>[round(row[0].upward),round(row[2].upward)]),passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}



const old=JSON.parse(readFileSync(new URL('./results/grip_joint_web/paired.json',import.meta.url)));
const ramps=[...old.braking.rows,...old.confirm.rows,...old.fresh.rows];
const missed=ramps.filter(r=>!r.joint.passed);
assert.equal(missed.length,10);
const guarded=ramps.filter(r=>r.joint.passed&&!r.wide.passed);
const safe=ramps.filter(r=>r.joint.passed&&r.wide.passed);
const seed=Number(process.argv[5]);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const avg=a=>a.length?sum(a)/a.length:null;
const dims=[.03,.055,.85,.03,.065,.85,.03,.05,1.6,.7,1.3,.03,.055,1.6,.7,1.3];
const score=r=>!r.passed?-66:r.active*5.-.081*r.upwardNs-.15*r.peak-9*(!r.speedOK)-25*r.rmse-.14*r.loadTV;
const describe=r=>[r.passed?r.active:-1,r.upwardNs,r.peak,r.actual,r.speedOK,score(r),r.rmse,r.loadTV];
const policy=()=>JSON.parse(readFileSync(new URL('./results/grip_reserve_web/policy.json',import.meta.url)));
function exact(previous,actual){
 for(const k of ['passed','actual','active','upwardNs','peak','ticks','activeNs','state','speedOK'])
    assert.equal(actual[k],previous[k],k);
}
if(mode==='cache'){
 for(const c of missed){
  const w={reserve:dims.map(x=>0)};
  const a=run(c,w),b=run(c,w);
  console.log(a.ticks,b.ticks,a.peak,b.peak,a.upwardNs,b.upwardNs);
  exact(c.joint,a);
  assert.deepEqual(a,b);
 }
}
if(mode==='train'){
 const rows=[];
 let mean=dims.map(()=>0),sd=dims.map(d=>seed===3?d*.44:seed===2?d*.75:d);
 for(let epoch=0;epoch<10;epoch++){
  const batch=[];
  const cases=[missed[(epoch*3+seed)%10],missed[(epoch*3+seed+4)%10],missed[(epoch*3+seed+7)%10],
               guarded[(seed*3+epoch)%guarded.length],safe[(seed*47+epoch*17)%safe.length]];
  for(let i=0;i<13;i++){
    const reserve=mean.map((v,j)=>Math.min(dims[j]*2.6,Math.max(-dims[j]*2.6,v+normal()*sd[j])));
    const stats=[];
    for(const c of cases){
      const r=run(c,{reserve});
      stats.push(describe(r));
      if(!r.passed&&stats.length<4)break;
    }
    const scores=stats.map(s=>s[5]);
    const fitness=avg(scores)+.22*Math.min(...scores)+(scores.length===5?0:-18);
    batch.push({reserve,fitness,stats});
  }
  batch.sort((a,b)=>b.fitness-a.fitness);
  const elite=batch.slice(0,4);
  mean=mean.map((v,j)=>.29*v+.71*avg(elite.map(e=>e.reserve[j])));
  sd=sd.map((v,j)=>Math.max(.16*dims[j],.35*v+.65*Math.sqrt(avg(elite.map(e=>(e.reserve[j]-mean[j])**2)))));
  rows.push(...batch);
  console.log(seed,epoch,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats));
  write('train'+seed+'.json',{seed,rows});
 }
}
const NEW=7905341;
function trials(){
 const sets={};
 for(const [group,data] of Object.entries(old))if(data.rows){
  const k=group==='fresh'?'jointFresh':group;
  sets[k]=data.rows.map(({wide,joint,...settings})=>settings);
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
const legacy=k=>old[k==='jointFresh'?'fresh':k];
const eligible=Object.entries(groups).flatMap(([g,rows])=>rows.map((c,i)=>({g,i,c})));
const priorKey=({g,i})=>[g,i].join('/');
const plans=['braking','confirm','jointFresh'];
if(mode==='baseline'){
 const rows=[];
 for(const {g,i,c} of eligible.filter(o=>o.g!=='fresh')){
   const joint=run(c,undefined);
   exact(legacy(g).rows[i].joint,joint);
   rows.push({g,i,c,joint});
   if(!(rows.length%20))console.log('Baseline',rows.length);
 }
 write('baseline.json',rows);
}
const summarize=stats=>{
 const passed=stats.filter(r=>r[0]>=0),n=stats.length;
 return {n,losses:n-passed.length,active:sum(passed.map(r=>r[0])),
   support:round(avg(passed.map(r=>r[1]))),speed:passed.filter(r=>r[4]).length,quality:round(avg(passed.map(r=>r[5]))),
   rmse:round(avg(passed.map(r=>r[6]))),tv:round(avg(passed.map(r=>r[7])))};
};
const extra=old.changes.rows.filter(c=>c.end<c.speed);
const hardOrder=[8,7,2,6,3,4,0,1,9,5].map(i=>missed[i]);
const ranker=(a,b)=>(a.losses-b.losses)||(b.n-a.n)||b.quality-a.quality;
const test=(cases,weights,tolerance)=>{
 const stats=[];
 for(const c of cases){
   stats.push(describe(run(c,weights)));
   if(stats.filter(t=>t[0]<0).length>tolerance)break;
 }
 return {stats,...summarize(stats)};
};
const label=r=>[r.seed,r.i,r.n,r.losses,r.active,r.support,r.rmse,r.tv,r.quality].join(' ');
if(mode==='rank'){
 const selected=[];
 const proposals=read('train'+seed).rows.map((r,i)=>({...r,i})).sort((a,b)=>b.fitness-a.fitness);
 for(const {reserve,i} of proposals.slice(0,38)){
   const row={i,seed,reserve,...test(hardOrder,{reserve},0)};
   selected.push(row);
   console.log(label(row));
   write('rank'+seed+'.json',selected);
 }
}
const rounded=xs=>xs.length?round(avg(xs)):null;
function groupSummary(rows,key){
 const ok=rows.filter(r=>r[key].passed).map(r=>r[key]);
 const active=sum(ok.map(r=>r.active));
 return {n:rows.length,passed:ok.length,speedOK:ok.filter(r=>r.speedOK).length,active,
   allActive:ok.filter(r=>r.active===4).length,upwardNs:rounded(ok.map(r=>r.upwardNs)),
   rmse:rounded(ok.map(r=>r.rmse)),loadTV:rounded(ok.map(r=>r.loadTV)),activeNs:active?round(sum(ok.map(r=>r.activeNs))/active):null,peak:rounded(ok.map(r=>r.peak))};
}
function compare(rows,names=['joint','reserve']){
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
 assert.deepEqual(params.gripReserve,policy());
 assert.deepEqual(params.gripJoint,JSON.parse(readFileSync(new URL('./results/grip_joint_web/policy.json',import.meta.url))));
 for(const {g,i,c} of choices){
   const joint=g==='fresh'?run(c,undefined):legacy(g).rows[i].joint;
   const reserve=run(c,params.gripReserve);
   if(!(c.speed>c.end))exact(joint,reserve);
   rows.push({g,i,trial:{...c,joint,reserve}});
   console.log(g,i,joint.state,reserve.state,joint.active,reserve.active,joint.upwardNs,reserve.upwardNs);
 }
 write('pair'+part+'.json',rows);
}
if(mode==='merge'){
 const baseline=new Map(read('baseline').map(t=>[priorKey(t),t]));
 const result={},all=Array.from({length:seed},(_,i)=>read('pair'+i)).flat();
 assert.equal(all.length,eligible.length);
 for(const [k,scenarios] of Object.entries(groups)){
   const rows=scenarios.map((c,j)=>{
      const {joint,reserve,...setting}=all.find(({g,i})=>g===k&&i===j).trial;
      assert.deepEqual(setting,c);
      if(k==='fresh')return {...c,joint,reserve};
      const ref=baseline.get(priorKey({g:k,i:j}));
      assert.deepEqual(c,ref.c);
      exact(joint,ref.joint);
      if(!(c.speed>c.end))assert.deepEqual(reserve,ref.joint);
      return {...c,joint:ref.joint,reserve};
   });
   result[k]={rows,stats:compare(rows)};
   console.log(k,JSON.stringify(result[k].stats));
 }
 const historical=plans.flatMap(g=>result[g].rows);
 const bySurface=rows=>Object.fromEntries(['dry','low','smooth','patch'].map(name=>
    [name,compare(rows.filter(c=>(c.mu==null?'dry':typeof c.mu==='number'?'low':c.mu)===name))]));
 result.bySurface={historical:bySurface(historical),fresh:bySurface(result.fresh.rows)};
 result.archive=compare(Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>result[g].rows));
 const cases=historical.filter(c=>!c.joint.passed);
 assert.equal(cases.length,10);
 result.historical=compare(historical);
 result.missed=compare(cases);
 result.seed=NEW;
 write('paired.json',result);
}
if(mode==='smoke'){
 const paired=read('paired');
 assert.equal(paired.missed.reserve.passed,10);
 assert.deepEqual(params.gripReserve,policy());
 for(const r of [...plans.flatMap(g=>paired[g].rows).filter(r=>!r.joint.passed),
                 paired.surface.rows[0],paired.changes.rows[1],...paired.fresh.rows.slice(0,4)]){
   assert.deepEqual(run(r,params.gripReserve),r.reserve);
   assert.deepEqual(run(r,undefined),r.joint);
 }
 for(const {g,i,c} of eligible){
   const {joint,reserve,...setting}=paired[g].rows[i];
   assert.deepEqual(setting,c);
   if(g!=='fresh')exact(legacy(g).rows[i].joint,joint);
   if(!(c.speed>c.end))assert.deepEqual(joint,reserve);
 }
 for(const g of Object.keys(groups))assert.deepEqual(compare(paired[g].rows),paired[g].stats);
 assert.deepEqual(read('training').reserve,policy().reserve);
 console.log('PASS reserve archive, active contacts, ramp definitions and deployed policy');
}
const ids=[1,2,3];
const guard=[...extra,...guarded];
const refined=s=>read('rank'+s).filter(t=>!t.losses).sort(ranker).slice(0,5);
if(mode==='cross'){
 const selected=[];
 for(const c of refined(seed)){
   const val=test(guard,c,3);
   const x={seed,i:c.i,hard:c.stats,reserve:c.reserve,...val};
   selected.push(x);
   console.log(label(x));
   write('cross'+seed+'.json',selected);
 }
 if(!selected.length)write('cross'+seed+'.json',[]);
}
const hold=safe.filter((_,i)=>i%4===0);
const candidates=s=>read('cross'+s).slice(0,1).filter(z=>z.n===guard.length);
if(mode==='hold'){
 const selected=[];
 for(const c of candidates(seed)){
   const val=test(hold,c,5);
   const x={seed,i:c.i,hard:c.hard,guard:c.stats,reserve:c.reserve,...val};
   selected.push(x);
   console.log(label(x));
   write('hold'+seed+'.json',selected);
 }
 if(!selected.length)write('hold'+seed+'.json',[]);
}
const winners=()=>ids.flatMap(s=>read('hold'+s)).concat(read('validate')).filter(c=>c.n===hold.length)
    .map(c=>({seed:c.seed,i:c.i,reserve:c.reserve,...summarize([...c.hard,...c.guard,...c.stats])}));
const utility=r=>r.active/r.n*4.8-r.support*.23-r.rmse*42-r.tv*.22-r.losses*.75-(r.n-r.speed)*.10;
const ordered=()=>winners().filter(r=>r.losses<=3).sort((a,b)=>utility(b)-utility(a));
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
   screening[method]=ids.flatMap(s=>read(method+s)).map(({reserve,guard,hard,stats,...rest})=>rest);
 }
 const {reserve,guard:trigger,hard,stats,...validation}=read('validate');
 screening.validate=[validation];
 const archive={training,screening,finalists,chosen,
    proposalEpisodes:sum(training.map(t=>t.episodes)),screeningEpisodes:sum(Object.values(screening).flat().map(c=>c.n)),
    proposalsPerEpoch:13,eliteCount:4,reserve:chosen.reserve};
 write('training.json',archive);
 write('policy.json',{reserve:chosen.reserve});
 console.log('Selected',label(chosen),'training',archive.proposalEpisodes,'screening',archive.screeningEpisodes);
}
// Verify the lowest-impulse finalist that retained at least 40/41 scenarios.
if(mode==='validate'){
 const c=ids.flatMap(i=>read('cross'+i)).filter(t=>t.n===guard.length&&t.losses<=1)
     .sort((a,b)=>a.support-b.support)[0];
 const val=test(hold,c,60);
 const x={seed:c.seed,i:c.i,hard:c.hard,guard:c.stats,reserve:c.reserve,...val};
 console.log(label(x));
 write('validate.json',x);
}
// Low-impulse finalist selected on the development set. Test it separately,
// without updating either controller from confirmation scores.
if(mode==='alternate'){
 const record=read('training');
 const low=record.finalists.slice().sort((a,b)=>a.support-b.support)[0];
 const rows=[];
 for(const trial of groups.fresh){
   const r=run(trial,{reserve:low.reserve});
   rows.push(r);
   console.log('alternate',rows.length,r.state,r.active,r.upwardNs);
 }
 write('alternative.json',{seed:low.seed,index:low.i,rows});
}
if(mode==='altHard'){
 const low=read('training').finalists.slice().sort((a,b)=>a.support-b.support)[0];
 const rows=missed.map(c=>run(c,{reserve:low.reserve}));
 assert.ok(rows.every(r=>r.passed));
 write('alternativeHard.json',rows);
 console.log('Hard',JSON.stringify(summarize(rows.map(describe))));
}
if(mode==='contrast'){
 const alt=read('alternative'),paired=read('paired');
 assert.equal(alt.rows.length,paired.fresh.rows.length);
 const rows=paired.fresh.rows.map(({joint,reserve},i)=>({joint,reserve,low:alt.rows[i]}));
 const summary=compare(rows,['joint','reserve','low']);
 const hard=read('alternativeHard');
 const hardRows=plans.flatMap(g=>paired[g].rows).filter(c=>!c.joint.passed)
     .map(({joint,reserve},i)=>({joint,reserve,low:hard[i]}));
 const hardSummary=compare(hardRows,['joint','reserve','low']);
 const vsReserve=compare(rows,['reserve','low']);
 const hardPair=compare(hardRows,['reserve','low']);
 write('comparison.json',{...alt,summary,vsJoint:compare(rows,['joint','low']),vsReserve,hard,hardSummary,hardPair});
 console.log(JSON.stringify(summary));
}
