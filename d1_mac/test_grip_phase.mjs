// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Phase} from './grip_online.js';

const [dir,mode='smoke',out='d1_mac/results/grip_phase_web']=process.argv.slice(2);
const stages=['cache','train','rank','screen','freeze','pair','merge','ablate','contrast','smoke'];
assert.ok(dir&&stages.includes(mode),'Expected a site directory and a stage from GRIP_PHASE_WEB.md');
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
  const {phasePolicy,phaseTree,phaseAlt,marginPolicy,marginAlt,marginTree,...grip}=nav.grip;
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

function run({speed,end=speed,mu=null,low=.38,high=.72,offset=0,start=3,duration=1.3,route='stairs_80'},weights,ablate,log){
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
  const nav=new Navigator({...params,gripPhase:deployed?weights:undefined});
  if(weights&&!deployed)
    nav.grip=new Phase({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,...params.gripJoint,...params.gripReserve,...params.gripAxle,...params.gripMargin,...weights});
  if(ablate)nav.grip.phaseAblate=ablate;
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
      const pitchBefore=sim.pitch;
      nav.step(sim,{speed:command});
      if(log)log.push({pitch:Math.abs(pitchBefore),risk:nav.grip.phaseRisk,
        active:nav.grip.phaseWindow,next:Math.abs(sim.pitch),choice:nav.grip.phaseChoice});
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
    return {...(mode==='screen'?{entryFeatures:nav.grip.phaseEntry}:{}),stages,frontCapMs,rearCapMs,frontNegMs,rearNegMs,p95,reserveCost:round(reserveCost),
      rmse:countCmd?round(Math.sqrt(sumErr/countCmd)):null,loadTV:round(variation),
      shift:nav.grip.shift||0,gain:round(gain),
      air:events.map(row=>[row[0].maxAir,row[2].maxAir]),
      edgeNs:events.map(row=>[round(row[0].upward),round(row[2].upward)]),
      passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),
      speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}

const old=JSON.parse(readFileSync(new URL('./results/grip_margin_web/paired.json',import.meta.url)));
const plans=['braking','confirm','jointFresh','reserveFresh','axleFresh','marginFresh'];
const legacy=k=>old[k==='marginFresh'?'fresh':k];
const ramps=plans.flatMap(k=>legacy(k).rows);
const misses=old.fresh.rows.filter(c=>c.axle.active>c.margin.active);
const moving=misses.filter(c=>typeof c.mu==='string');
const lost=misses.filter(c=>typeof c.mu==='number');
const guarded=ramps.filter(c=>!c.axle.passed);
const other=ramps.filter(c=>!misses.includes(c)&&!guarded.includes(c));
const weak=other.filter(c=>c.margin.active<4).sort((a,b)=>b.margin.rmse-a.margin.rmse);
const safe=other.filter(c=>c.margin.active===4);
const extras=old.changes.rows.filter(c=>c.speed>c.end);
const suite=[...misses,...guarded,...weak,...extras,...safe];
assert.equal(suite.length,664);
assert.equal(new Set(suite).size,664);
const seed=Number(process.argv[5]);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const avg=a=>a.length?sum(a)/a.length:null;
const rounded=xs=>xs.length?round(avg(xs)):null;
const dims=[.025,.058,.025,.058,.034,.065,.034,.065,.95,.95,.75,.75,.35,.35,.68,.68];
const wheel={phase:dims.map(()=>0)};
const score=r=>!r.passed?-128:r.active*9+16*(r.active===4)-.019*r.upwardNs-.20*r.peak-8*(!r.speedOK)
   -210*r.rmse-70*r.p95-.42*r.reserveCost-.023*(r.frontCapMs+r.frontNegMs+r.rearCapMs+r.rearNegMs);
// 0..5: active count or -1 on failure, impulse, pitch, speed, speed gate, return.
// 6..13: RMSE, share variation, F/R positive and negative limits, P95, reserve cost.
const describe=r=>[r.passed?r.active:-1,r.upwardNs,r.peak,r.actual,r.speedOK,score(r),r.rmse,r.loadTV,r.frontCapMs,r.rearCapMs,r.frontNegMs,r.rearNegMs,r.p95,r.reserveCost];
const policy=()=>JSON.parse(readFileSync(new URL('./results/grip_phase_web/policy.json',import.meta.url)));
function exact(previous,actual){
 for(const k of ['passed','actual','active','upwardNs','peak','ticks','activeNs','state','speedOK','frontCapMs','rearCapMs','frontNegMs','rearNegMs','p95','reserveCost','rmse','loadTV'])
    assert.equal(actual[k],previous[k],k);
}
if(mode==='cache'){
 for(const c of [...misses,...guarded]){
   const a=run(c,wheel),b=run(c,wheel);
   assert.deepEqual(a,b);
   console.log(c.mu,c.margin.active,a.active,a.state,a.rmse);
 }
}
if(mode==='train'){
 const rows=[];
 let mean=dims.map((_,i)=>i===8||i===9?.60:i===1||i===3?-.026:0);
 let sd=dims.map(d=>seed===3?d*.43:seed===2?d*.70:d);
 for(let epoch=0;epoch<10;epoch++){
  const batch=[];
  const cases=[moving[(seed+2*epoch)%moving.length],moving[(seed+2*epoch+1)%moving.length],
    lost[(seed+epoch)%lost.length],guarded[epoch%guarded.length],weak[(seed*11+epoch*7)%weak.length],safe[(seed*17+epoch*41)%safe.length]];
  for(let i=0;i<12;i++){
    const phase=mean.map((v,j)=>Math.min(dims[j]*2.6,Math.max(-dims[j]*2.6,v+normal()*sd[j])));
    const stats=[];
    for(const c of cases){
      const r=run(c,{phase});
      stats.push(describe(r));
      if(!r.passed)break;
    }
    const scores=stats.map(s=>s[5]);
    const fitness=avg(scores)+.20*Math.min(...scores)+(scores.length===cases.length?0:-36);
    batch.push({phase,fitness,stats});
  }
  batch.sort((a,b)=>b.fitness-a.fitness);
  const elite=batch.slice(0,4);
  mean=mean.map((v,j)=>.31*v+.69*avg(elite.map(e=>e.phase[j])));
  sd=sd.map((v,j)=>Math.max(.14*dims[j],.33*v+.67*Math.sqrt(avg(elite.map(e=>(e.phase[j]-mean[j])**2)))));
  rows.push(...batch);
  console.log(seed,epoch,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats.map(x=>x[0])));
  write('train'+seed+'.json',{seed,rows});
 }
}
// Declared before the search. Only pair/ablate evaluate the new curves,
// once the policy has been selected and rebuilt into the local site.
const NEW=4917506;
function trials(){
 const sets={};
 for(const [group,data] of Object.entries(old))if(data.rows){
  const k=group==='fresh'?'marginFresh':group;
  sets[k]=data.rows.map(({axle,margin,...settings})=>settings);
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
const eligible=Object.entries(groups).flatMap(([g,rows])=>rows.map((c,i)=>({g,i,c})));

const summarize=stats=>{
 const passed=stats.filter(r=>r[0]>=0),n=stats.length;
 return {n,losses:n-passed.length,active:sum(passed.map(r=>r[0])),full:passed.filter(r=>r[0]===4).length,
   frontNegMs:round(avg(passed.map(r=>r[10]))),rearNegMs:round(avg(passed.map(r=>r[11]))),
   p95:round(avg(passed.map(r=>r[12]))),reserveCost:round(avg(passed.map(r=>r[13]))),
   support:round(avg(passed.map(r=>r[1]))),speed:passed.filter(r=>r[4]).length,quality:round(avg(passed.map(r=>r[5]))),
   frontCapMs:round(avg(passed.map(r=>r[8]))),rearCapMs:round(avg(passed.map(r=>r[9]))),rmse:round(avg(passed.map(r=>r[6]))),tv:round(avg(passed.map(r=>r[7])))};
};

const ids=[1,2,3];
const trainingBench=[...misses,...guarded,...safe.filter((c,i)=>i%79===0)];
const label=r=>[r.seed,r.i,r.n,r.losses,r.active,r.full,r.rmse,r.quality].join(' ');
if(mode==='rank'){
 const selected=[];
 const proposals=read('train'+seed).rows.map((r,i)=>({...r,i})).sort((a,b)=>b.fitness-a.fitness);
 for(const {phase,i} of proposals.slice(0,10)){
   const stats=trainingBench.map(c=>describe(run(c,{phase})));
   const row={i,seed,phase,stats,...summarize(stats)};
   selected.push(row);
   console.log(label(row));
   write('rank'+seed+'.json',selected);
 }
}
const priority=r=>-r.losses*200+r.quality;
function finalists(){
 const options=ids.flatMap(s=>read('rank'+s)).sort((a,b)=>priority(b)-priority(a));
 const first=options[0];
 const complement=c=>sum(c.stats.map((r,i)=>r[0]===4&&first.stats[i][0]<4?1:0));
 const alt=options.filter(c=>c.seed!==first.seed);
 const merit=c=>priority(c)+1.25*complement(c);
 const second=alt.sort((a,b)=>merit(b)-merit(a))[0];
 return [{seed:0,i:-1,...wheel},first,second];
}
if(mode==='screen'){
 const {i,phase,seed:id}=finalists()[seed];
 const stats=[],x=[];
 for(const c of suite){
   const r=run(c,{phase});
   stats.push(describe(r));x.push(r.entryFeatures);
   if(stats.length%64===0)console.log(seed,i,stats.length,summarize(stats).losses);
 }
 write('screen'+seed+'.json',{seed:id,i,phase,stats,x,...summarize(stats)});
 console.log('Full audit',seed,id,i,JSON.stringify(summarize(stats)));
}
// Offline policy selection at the first nonzero correction. Each training
// observation has complete returns for no action and both learned responses.

const observed=['speedError','filteredError','speed','pitch','gyro','preview','frontContact','rearContact',
                'frontLoad','forecast','slip','braking','frontDrive','rearDrive','frontGate','rearGate','handoff'];
const value=(old,r)=>{
 if(old[0]<0)return r[0]<0?0:370+5*(r[0]===4);
 if(r[0]<0)return -420;
 return r[5]-old[5];
};
function fitSelector(actions){
 const x=actions[0].x;
 for(const a of actions)assert.deepEqual(x,a.x);
 const valid=x.flatMap((p,i)=>p?[i]:[]);
 const cost=actions.map(a=>a.stats.map((r,i)=>value(actions[0].stats[i],r)));
 const cuts=[];
 for(let feature=0;feature<observed.length;feature++){
  const z=valid.map(j=>x[j][feature]).sort((a,b)=>a-b);
  // Resolve velocity and pitch changes more finely after a residual training fall.
  const bins=feature===2?50:feature===3?16:10;
  for(const cut of new Set(Array.from({length:bins-1},(_,k)=>z[Math.floor(z.length*(k+1)/bins)]))){
   cuts.push({feature,cut,mask:Uint8Array.from(x,v=>v&&v[feature]<=cut?1:0)});
  }
 }
 const min=22,complexity=34;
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
 // Spend at most one additional split per leaf on a three-level trunk.
 function refine(t,rows){
   if(t.mode!=null)return solve(rows,1);
   const {feature,cut}=t;
   const left=refine(t.left,rows.filter(i=>x[i][feature]<=cut));
   const right=refine(t.right,rows.filter(i=>x[i][feature]>cut));
   return {score:left.score+right.score-complexity,tree:{feature,cut,left:left.tree,right:right.tree}};
 }
 const alternatives=[];
 for(const depth of [1,2,3,4]){
   const {score,tree}=depth===4?refine(alternatives[2].tree,valid):solve(valid,depth);
   const usage=[0,0,0];
   const selected=x.map((p,i)=>{
     let t=tree;
     while(p&&t.mode==null)t=p[t.feature]<=t.cut?t.left:t.right;
     const m=p?t.mode:0;
     usage[m]++;
     return actions[m].stats[i];
   });
   const fixed=selected.slice(0,misses.length).filter(v=>v[0]===4).length;
   const failures=selected.flatMap((v,i)=>v[0]<0?[i]:[]);
   alternatives.push({depth,score:round(score),fixed,failures,usage,tree,metrics:summarize(selected)});
 }
 const best=alternatives.reduce((a,b)=>a.score>=b.score?a:b);
 return {observed,min,complexity,alternatives,best};
}

if(mode==='freeze'){
 const actions=finalists().map((t,j)=>{
   const result=read('screen'+j);
   assert.deepEqual(t.phase,result.phase);
   assert.equal(result.n,suite.length);
   return result;
 });
 const reduced=actions.map(({x,stats,...r})=>r);
 const {observed:features,min,complexity,alternatives,best}=fitSelector(actions);
 const chosen=best.metrics;
 const policy={phase:actions[1].phase,phaseAlt:actions[2].phase,phaseTree:best.tree};
 console.log('Screening',reduced.map(r=>label(r)),JSON.stringify(best));
 const training=ids.map(s=>{
    const epochs=[],rows=read('train'+s).rows;
    assert.equal(rows.length,120);
    for(let e=0;e<10;e++){
       const batch=rows.slice(e*12,(e+1)*12);
       epochs.push({epoch:e,episodes:sum(batch.map(c=>c.stats.length)),
          best:round(batch[0].fitness),elite:rounded(batch.slice(0,4).map(c=>c.fitness)),
          stoppedEarly:batch.filter(r=>r.stats.length<6).length});
    }
    return {seed:s,episodes:sum(epochs.map(e=>e.episodes)),epochs};
 });
 const rank=ids.flatMap(s=>read('rank'+s)).map(({phase,stats,...r})=>r);
 const archive={training,rank,finalists:reduced,chosen,proposalEpisodes:sum(training.map(t=>t.episodes)),
    screeningEpisodes:sum(rank.map(r=>r.n))+3*suite.length,
    proposalsPerEpoch:12,eliteCount:4,features,min,complexity,alternatives,policy};
 write('training.json',archive);
 write('policy.json',policy);
 console.log('Selected',chosen,'training',archive.proposalEpisodes,'screening',archive.screeningEpisodes);
}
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
function compare(rows,names=['margin','phase']){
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
function metrics(rows){
 const pair=compare(rows);
 pair.wheel=groupSummary(rows,'wheel');
 pair.common=compare(rows,['margin','wheel','phase']);
 return pair;
}
// Descriptive, closed-loop alert check, not a probability calibration.
// Predict an 18-degree pitch excursion within the next 100 ms, among
// windows that do not already exceed the threshold.
function predictions(frames){
 const counts={high:[0,0],low:[0,0],choice:frames.at(-1).choice};
 const limit=Math.PI/10;
 for(let i=0;i+5<=frames.length;i++){
   const r=frames[i];
   if(!r.active||r.pitch>=limit)continue;
   const target=counts[r.risk>=.25?'high':'low'];
   target[0]++;
   if(frames.slice(i,i+5).some(v=>v.next>=limit))target[1]++;
 }
 return counts;
}
function predictionTotals(rows){
 const totals={high:[0,0],low:[0,0],usage:[0,0,0]};
 for(const {forecast:f} of rows){
   for(const k of ['high','low'])for(const i of [0,1])totals[k][i]+=f[k][i];
   totals.usage[f.choice]++;
 }
 return totals;
}
// Resample complete command curves, preserving the paired outcomes on
// the four surfaces and the common-success denominator for velocity.
function intervals(rows){
 const seed=449211,draws=5000;
 let state=seed;
 const batches=[];
 for(let i=0;i<rows.length;i+=4){
   const group=rows.slice(i,i+4);
   assert.deepEqual(group.map(r=>r.mu),[null,group[0].low,'smooth','patch']);
   for(const field of ['speed','end','start','duration','low','high','offset'])
      assert.ok(group.every(c=>c[field]===group[0][field]));
   const common=group.filter(c=>c.margin.passed&&c.phase.passed);
   batches.push([sum(group.map(c=>c.phase.passed-c.margin.passed)),
      sum(group.map(c=>(c.phase.passed&&c.phase.active===4)-(c.margin.passed&&c.margin.active===4))),
      sum(common.map(c=>c.phase.rmse-c.margin.rmse)),common.length]);
 }
 const distribution=[[],[],[]],m=batches.length;
 for(let t=0;t<draws;t++){
    const a=[0,0,0,0];
    for(let j=0;j<m;j++){
      state=(Math.imul(1664525,state)+1013904223)>>>0;
      const r=batches[Math.floor(m*state/4294967296)];
      for(let k=0;k<4;k++)a[k]+=r[k];
    }
    for(let k=0;k<2;k++)distribution[k].push(100*a[k]/rows.length);
    if(a[3])distribution[2].push(a[2]/a[3]);
 }
 const ci=values=>{
   values.sort((a,b)=>a-b);
   return [.025,.975].map(q=>round(values[Math.floor(values.length*q)]));
 };
 return {seed,draws,curves:m,passedPP:ci(distribution[0]),allActivePP:ci(distribution[1]),
    commonRMSE:ci(distribution[2])};
}
const priorityGroup=({g})=>g==='fresh'?3:g==='marginFresh'?2:plans.includes(g)?1:0;
if(mode==='pair'){
 const [part,total]=process.argv[5].split('/').map(Number);
 const ordered=eligible.slice().sort((a,b)=>priorityGroup(b)-priorityGroup(a));
 const choices=ordered.filter((r,i)=>i%total===part);
 const rows=[];
 assert.deepEqual(params.gripPhase,policy());
 assert.deepEqual(params.gripMargin,JSON.parse(readFileSync(new URL('./results/grip_margin_web/policy.json',import.meta.url))));
 for(const {g,i,c} of choices){
   const margin=run(c,undefined);
   if(g!=='fresh')exact(legacy(g).rows[i].margin,margin);
   const start=run(c,wheel);
   const flags=[];
   const phase=run(c,params.gripPhase,undefined,flags);
   const forecast=predictions(flags);
   if(!(c.speed>c.end)){exact(margin,phase);exact(margin,start)}
   if(!forecast.choice)exact(start,phase);
   rows.push({g,i,trial:{...c,margin,wheel:start,phase,forecast}});
   console.log(g,i,...[margin,start,phase].flatMap(r=>[r.passed?r.active:-1,r.rmse]),forecast.choice);
 }
 write('pair'+part+'.json',rows);
}
if(mode==='merge'){
 const result={},all=Array.from({length:seed},(_,i)=>read('pair'+i)).flat();
 assert.equal(all.length,eligible.length);
 for(const [k,scenarios] of Object.entries(groups)){
   const rows=scenarios.map((c,j)=>{
      const {margin,phase,wheel:start,forecast,...setting}=all.find(({g,i})=>g===k&&i===j).trial;
      assert.deepEqual(setting,c);
      if(k!=='fresh')exact(legacy(k).rows[j].margin,margin);
      if(!(c.speed>c.end)){assert.deepEqual(margin,phase);assert.deepEqual(margin,start)}
      return {...c,margin,wheel:start,phase,forecast};
   });
   result[k]={rows,stats:metrics(rows)};
   console.log(k,...['margin','wheel','phase'].flatMap(n=>[result[k].stats[n].passed,result[k].stats[n].allActive,result[k].stats[n].rmse]));
 }
 const history=plans.flatMap(g=>result[g].rows);
 const bySurface=rows=>Object.fromEntries(['dry','low','smooth','patch'].map(name=>
    [name,metrics(rows.filter(c=>(c.mu==null?'dry':typeof c.mu==='number'?'low':c.mu)===name))]));
 result.bySurface={historical:bySurface(history),fresh:bySurface(result.fresh.rows)};
 result.archive=metrics(Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>result[g].rows));
 result.historical=metrics(history);
 result.regressions=metrics(result.marginFresh.rows.filter((_,i)=>misses.includes(old.fresh.rows[i])));
 result.forecast={historical:predictionTotals(history),fresh:predictionTotals(result.fresh.rows)};
 result.intervals=intervals(result.fresh.rows);
 result.variable=metrics(result.fresh.rows.filter(c=>typeof c.mu==='string'));
 result.seed=NEW;
 write('paired.json',result);
}

// This experiment removes only the new closed-loop constraint or projection.
// The old wheel controller and first-observation selector are unchanged.
if(mode==='ablate'){
 const removal=process.argv[5];
 assert.ok(['contact','preview'].includes(removal));
 assert.deepEqual(params.gripPhase,policy());
 const trials=[...misses,...groups.fresh];
 const rows=trials.map((c,i)=>{
   const row=run(c,params.gripPhase,removal);
   console.log(removal,i,row.state,row.active,row.rmse);
   return row;
 });
 write(removal+'.json',rows);
}
if(mode==='contrast'){
 const p=read('paired');
 const source=[...p.marginFresh.rows.filter((r,i)=>misses.includes(old.fresh.rows[i])),...p.fresh.rows];
 const contact=read('contact'),preview=read('preview');
 const names=['margin','wheel','contact','preview','phase'];
 assert.equal(source.length,contact.length);
 assert.equal(source.length,preview.length);
 const rows=source.map(({margin,wheel,phase,forecast,...c},i)=>({...c,margin,wheel,contact:contact[i],preview:preview[i],phase}));
 const historical=compare(rows.slice(0,misses.length),names);
 const fresh=compare(rows.slice(misses.length),names);
 write('ablation.json',{historical,fresh,rows});
 for(const [set,data] of Object.entries({historical,fresh}))
   for(const key of names)console.log(set,key,data[key].passed,data[key].allActive,data[key].rmse);
}
if(mode==='smoke'){
 const p=read('paired'),t=read('training'),a=read('ablation');
 assert.deepEqual(params.gripPhase,policy());
 assert.deepEqual(params.gripPhase,t.policy);
 assert.equal(p.seed,NEW);
 assert.deepEqual(p.intervals,intervals(p.fresh.rows));
 assert.deepEqual(p.variable,metrics(p.fresh.rows.filter(c=>typeof c.mu==='string')));
 assert.equal(p.fresh.rows.length,128);
 assert.equal(a.rows.length,misses.length+p.fresh.rows.length);
 const byCase=new Map();
 for(const g of [...plans,'changes'])
   legacy(g).rows.forEach((c,i)=>byCase.set(c,p[g].rows[i].phase));
 // Compare the browser build to the selected cached-prefix runs.
 assert.deepEqual(summarize(suite.map(c=>describe(byCase.get(c)))),t.chosen);
 for(const [group,i] of [['marginFresh',6],['marginFresh',59],['marginFresh',61],['fresh',1],['fresh',42],['fresh',83]]){
   const c=p[group].rows[i],flags=[];
   assert.deepEqual(run(c,undefined),c.margin);
   assert.deepEqual(run(c,wheel),c.wheel);
   assert.deepEqual(run(c,params.gripPhase,undefined,flags),c.phase);
   assert.deepEqual(predictions(flags),c.forecast);
   assert.ok(flags.some(r=>r.active));
   assert.ok(flags.every(r=>r.risk>=0&&r.risk<=1&&(r.active||r.risk===0)));
 }
 for(const i of [1,misses.length+19])for(const name of ['contact','preview']){
    const c=a.rows[i];
    assert.deepEqual(run(c,params.gripPhase,name),c[name]);
 }
 const nav=new Navigator(params);
 assert.ok(nav.grip.phasePolicy);
 for(const w of [nav.grip.marginPolicy,nav.grip.marginAlt])
   for(let i=0;i<12;i++)if(i!==2&&i!==5)assert.equal(w[i],0);
 nav.grip.reset();
 assert.deepEqual(nav.grip.contactPhase,[0,0]);
 assert.equal(nav.grip.phaseRisk,0);
 assert.equal(nav.grip.phaseWindow,false);
 assert.equal(nav.grip.phaseChoice,0);
 assert.throws(()=>new Navigator({...params,gripPhase:{phase:[]}}),/Invalid contact phase/);
 console.log('PASS',eligible.length,'paired scenarios, selector and deployment agreement, 22 live WASM replays.');
}
if(mode==='smoke'){
 const p=read('paired'),a=read('ablation');
 for(const {g,i,c} of eligible){
   const {margin,wheel:start,phase,forecast,...setting}=p[g].rows[i];
   assert.deepEqual(setting,c);
   if(g!=='fresh')assert.deepEqual(margin,legacy(g).rows[i].margin);
   if(!(c.speed>c.end))assert.deepEqual(margin,phase);
   if(!forecast.choice)assert.deepEqual(start,phase);
 }
 for(const g of Object.keys(groups))assert.deepEqual(p[g].stats,metrics(p[g].rows));
 assert.deepEqual(p.archive,metrics(Object.keys(groups).filter(g=>g!=='fresh').flatMap(g=>p[g].rows)));
 const history=plans.flatMap(g=>p[g].rows);
 assert.deepEqual(p.historical,metrics(history));
 assert.deepEqual(p.forecast,{historical:predictionTotals(history),fresh:predictionTotals(p.fresh.rows)});
 const ref=[...p.marginFresh.rows.filter((_,i)=>misses.includes(old.fresh.rows[i])),...p.fresh.rows];
 for(const k of ['margin','wheel','phase'])assert.deepEqual(a.rows.map(r=>r[k]),ref.map(r=>r[k]));
 for(const [name,rows] of [['historical',a.rows.slice(0,misses.length)],['fresh',a.rows.slice(misses.length)]])
   assert.deepEqual(a[name],compare(rows,['margin','wheel','contact','preview','phase']));
 // Unit test for the new layer only. Independent from the full rollouts.
 const parent=Object.getPrototypeOf(Phase.prototype),original=parent.step;
 const w=Array(16).fill(.1);
 const actor=new Phase({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,
   ...params.gripJoint,...params.gripReserve,...params.gripAxle,...params.gripMargin,phase:w});
 try{
   parent.step=()=>Array(6).fill(0);
   const surface={x:0,faces:[{x:.318,n:2,h:.08},{x:-.018,n:2,h:.08}]};
   const step=(forces,omega=0)=>actor.step({body:[.5,0,0,0,omega*.3],speed:.5},surface,null,null,forces);
   actor.braking=1;
   let out=step([60,60,60,60]);
   assert.deepEqual(actor.contactPhase,[.6,.6]);
   assert.equal(actor.phaseChanged,true);
   assert.ok(out.every(x=>x>0));
   out=step([0,60,60,60]);
   assert.equal(actor.frontContact,0);
   for(const j of [2,3,4])assert.equal(Math.abs(out[j]),0);
   for(const j of [0,1,5])assert.ok(out[j]>0);
   out=step([60,60,60,0]);
   for(const j of [0,1,5])assert.equal(Math.abs(out[j]),0);
   for(const j of [2,3,4])assert.ok(out[j]>0);
   assert.equal(actor.phaseRisk,0);
   out=step([0,0,0,0],5);
   assert.equal(actor.phaseRisk,1);
   assert.ok(out.every(x=>x===0));
   assert.equal(actor.phaseChanged,false);
   actor.braking=0;
   step([60,60,60,60]);
   assert.equal(actor.phaseWindow,false);
   assert.equal(actor.phaseRisk,0);
   actor.reset();
   assert.equal(actor.previewRisk,0);
 }finally{parent.step=original}
 console.log('PASS paired archive, ablations, projected pitch, unloading and support constraints.');
}
