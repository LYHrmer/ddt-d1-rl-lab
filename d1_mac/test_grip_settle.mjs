// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {stairRunner} from './grip_web_rollout.mjs';

const [dir,mode='smoke',out='d1_mac/results/grip_settle_web',shard]=process.argv.slice(2);
const stages=['train','rank','screen','freeze','pair','merge','ablate','contrast','smoke'];
assert.ok(dir&&stages.includes(mode),'Expected a site directory and a stage from GRIP_SETTLE_WEB.md');
if(['train','rank','screen'].includes(mode))assert.ok(['1','2','3'].includes(shard));
if(mode==='pair')assert.ok(['0/3','1/3','2/3'].includes(shard));
const {run,params,Navigator}=await stairRunner(dir,mode,{settle:true});
const round=v=>v==null?null:Math.round(v*10000)/10000;
const sum=a=>a.reduce((x,y)=>x+y,0);
const write=(file,data)=>writeFileSync(resolve(out,file),JSON.stringify(data,null,['paired.json','ablation.json'].includes(file)?0:2)+'\n');

const old=JSON.parse(readFileSync(new URL('./results/grip_phase_web/paired.json',import.meta.url)));
const seed=Number(shard);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const avg=a=>a.length?sum(a)/a.length:null;
const rounded=xs=>xs.length?round(avg(xs)):null;
const prior=old.fresh.rows;
const hard=prior.filter(c=>!c.phase.passed);
assert.equal(hard.length,4);
const safe=prior.filter(c=>c.phase.passed&&c.phase.active===4);
const weak=prior.filter(c=>c.phase.passed&&c.phase.active<4);
const reward=r=>!r.passed?-156:r.active*7+14*(r.active===4)-.061*r.upwardNs-.17*r.peak-9*(!r.speedOK)
    -176*r.rmse-58*r.p95-.1*r.reserveCost-.09*r.loadTV;
const score=r=>reward(r)-.46*r.recovery.reentries-.58*r.recovery.rebound
  -3*r.recovery.postLoad/Math.max(1,r.recovery.postN)-.009*r.recovery.on;
const dims=[.16,.11,.25,.23,.16,.18,.14,.2,.56,.56,.6,.55,.5,.04,.027,.063,.027,.063];
const initial=[.50,.22,.54,.23,.17,.31,.83,.25,.32,.35,.34,0,.22,.005,0,0,0,0];
function bound(w){
  const z=w.map((v,i)=>Math.min(initial[i]+dims[i]*2.9,Math.max(initial[i]-dims[i]*2.9,v)));
  z[1]=Math.max(.06,Math.min(z[1],.55));
  z[0]=Math.max(z[0],z[1]+.08);
  z[5]=Math.min(.85,Math.max(.07,z[5]));
  z[6]=Math.min(.970,Math.max(.45,z[6]));
  z[7]=Math.max(z[7],0);
  return z;
}
if(mode==='train'){
 const rows=[];
 let mean=initial;
 let sd=dims.map(d=>d*[0,1,.62,.3][seed]);
 for(let epoch=0;epoch<6;epoch++){
   const batch=[];
   const cases=[...hard,weak[(epoch*3+seed)%weak.length],safe[(epoch*11+seed)%safe.length]];
   for(let i=0;i<8;i++){
     const settle=bound(mean.map((v,j)=>v+(i?sd[j]*normal():0)));
     const stats=[];
     for(const c of cases){
       const r=run(c,{settle});
       stats.push([r.passed?r.active:-1,round(score(r)),r.rmse,r.upwardNs,r.recovery.reentries,r.recovery.exits]);
     }
     const values=stats.map(s=>s[1]);
     batch.push({settle,fitness:avg(values)+.13*Math.min(...values),stats});
   }
   batch.sort((a,b)=>b.fitness-a.fitness);
   const elite=batch.slice(0,3);
   mean=mean.map((v,j)=>.23*v+.77*avg(elite.map(e=>e.settle[j])));
   sd=sd.map((v,j)=>Math.max(.11*dims[j],.33*v+.67*Math.sqrt(avg(elite.map(e=>(e.settle[j]-mean[j])**2)))));
   rows.push(...batch);
   console.log(seed,epoch,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats.map(x=>x[0])));
   write('train'+seed+'.json',{seed,rows});
 }
}
const groups=['braking','confirm','jointFresh','reserveFresh','axleFresh','marginFresh','fresh'];
const ramps=groups.flatMap(k=>old[k].rows);
const changes=old.changes.rows.filter(c=>c.speed>c.end);
const suite=[...ramps,...changes];
assert.equal(suite.length,792);
const bench=[...new Set([...hard,...weak.slice(0,4),prior[14],
  ...old.marginFresh.rows.filter((_,i)=>[6,30,57,59,61].includes(i)),
  ...ramps.filter((c,i)=>i%39===3)])];
const digest=r=>[r.passed?r.active:-1,r.rmse,r.upwardNs,r.peak,r.speedOK,round(score(r)),r.recovery.reentries,r.recovery.exits];
function assess(cases,settle){
 const features=[];
 const stats=cases.map(c=>{
   const r=run(c,{settle});
   if(mode==='screen')features.push(r.entryFeatures);
   return digest(r);
 });
 const ok=stats.filter(x=>x[0]>=0);
 const fixed=cases.filter((c,i)=>!c.phase.passed&&stats[i][0]>=0).length;
 const lost=cases.filter((c,i)=>c.phase.passed&&stats[i][0]<0).length;
 const value=sum(stats.map((x,i)=>x[5]*(hard.includes(cases[i])?2:1)))-150*lost;
 return {settle,stats,features,n:cases.length,lost,fixed,full:ok.filter(x=>x[0]===4).length,
   active:sum(ok.map(x=>x[0])),rmse:rounded(ok.map(x=>x[1])),support:rounded(ok.map(x=>x[2])),
   quality:round(value)};
}
const rank=(a,b)=>b.fixed-a.fixed||a.lost-b.lost||b.quality-a.quality;
const short=({stats,features,...row})=>row;
if(mode==='rank'){
 const rows=read('train'+seed).rows;
 assert.equal(rows.length,48);
 const proposals=rows.slice().sort((a,b)=>b.fitness-a.fitness);
 const shortlist=[];
 for(const {settle} of proposals){
   if(shortlist.some(s=>s.settle.every((v,i)=>v===settle[i])))continue;
   if(shortlist.length>=6)break;
   const result=assess(bench,settle);
   shortlist.push(result);
   console.log('rank',seed,shortlist.length,result.fixed,result.lost,result.full,result.quality);
 }
 write('rank'+seed+'.json',shortlist.sort(rank));
}
if(mode==='screen'){
 const {settle}=read('rank'+seed)[0];
 const result=assess(suite,settle);
 console.log('screen',seed,JSON.stringify(short(result)));
 write('screen'+seed+'.json',result);
}

// Learn a context-dependent choice among the three active controllers.
// No fallback to the old fixed decision, including at low initial risk.
const fields=['cmd','err','deficit','preview','lean','frontContact','rearContact','capacity',
  'frontLoad','forecast','handoff','slip','braking','frontDrive','rearDrive','risk'];
function fit(actions){
 const inputs=actions[0].features;
 assert.equal(inputs.length,suite.length);
 for(const action of actions){
   assert.deepEqual(action.features,inputs);
   assert.equal(action.stats.length,inputs.length);
 }
 const valid=inputs.flatMap((x,i)=>x?[i]:[]);
 const cuts=fields.flatMap((_,k)=>{
   const values=valid.map(i=>inputs[i][k]).sort((a,b)=>a-b);
   const candidates=new Set(Array.from({length:11},(_,j)=>values[Math.floor(values.length*(j+1)/12)]));
   return [...candidates].map(cut=>({feature:k,cut,mask:inputs.map(x=>x&&x[k]<=cut)}));
 });
 const min=18,penalty=65;
 const rewards=actions.map(a=>a.stats.map(s=>s[0]<0?-680:s[5]));
 const leaf=(scores,n)=>{
   const value=Math.max(...scores);
   return {value,tree:{mode:scores.indexOf(value),n}};
 };
 // Two-split lookahead keeps the optimisation tractable. Refinement must
 // recoup its complexity cost on the training episodes in that leaf.
 function solve(ids,depth){
   const total=[0,0,0];
   for(const i of ids)for(let j=0;j<3;j++)total[j]+=rewards[j][i];
   let best=leaf(total,ids.length);
   if(depth===0||ids.length<2*min)return best;
   for(const {feature,cut,mask} of cuts){
     let count=0;
     const left=[0,0,0];
     for(const i of ids)if(mask[i]){
       count++;
       for(let j=0;j<3;j++)left[j]+=rewards[j][i];
     }
     if(count<min||ids.length-count<min)continue;
     const a=depth===1?leaf(left,count):solve(ids.filter(i=>mask[i]),depth-1);
     const b=depth===1?leaf(total.map((v,j)=>v-left[j]),ids.length-count):solve(ids.filter(i=>!mask[i]),depth-1);
     const value=a.value+b.value-penalty;
     if(value>best.value+1e-7)best={value,tree:{feature,cut,left:a.tree,right:b.tree}};
   }
   return best;
 }
 function refine(t,ids){
   if(t.mode!=null)return solve(ids,2).tree;
   const {feature,cut}=t;
   const split=i=>inputs[i][feature]<=cut;
   return {feature,cut,left:refine(t.left,ids.filter(split)),right:refine(t.right,ids.filter(i=>!split(i)))};
 }
 const alternatives=[];
 let tree=solve(valid,0).tree;
 for(let stage=0;stage<=2;stage++){
   if(stage)tree=refine(tree,valid);
   const usage=[0,0,0],failed=[],predicted=[];
   for(const [i,x] of inputs.entries()){
     let t=tree;
     while(x&&t.mode==null)t=x[t.feature]<=t.cut?t.left:t.right;
     const m=x?t.mode:0;
     usage[m]++;
     predicted.push(actions[m].stats[i]);
     if(predicted.at(-1)[0]===-1)failed.push(i);
   }
   const ok=predicted.filter(s=>s[0]>=0);
   alternatives.push({stage,usage,failed,tree,full:ok.filter(s=>s[0]===4).length,
      active:sum(ok.map(s=>s[0])),rmse:rounded(ok.map(s=>s[1])),support:rounded(ok.map(s=>s[2]))});
 }
 return {min,penalty,fields,alternatives};
}
const seeds=[1,2,3];
if(mode==='freeze'){
 const training=seeds.map(seed=>{
   const rows=read('train'+seed).rows,ranked=read('rank'+seed);
   const episodes=sum(rows.map(t=>t.stats.length));
   assert.equal(episodes,288);
   const epochs=[];
   for(let j=0;j<6;j++){
     const batch=rows.slice(j*8,j*8+8);
     epochs.push({mean:rounded(batch.map(t=>t.fitness)),best:batch[0]});
   }
   return {seed,episodes,epochs,rank:ranked.map(({stats,features,...v})=>v)};
 });
 const screen=seeds.map(seed=>read('screen'+seed));
 for(let i=0;i<3;i++)assert.deepEqual(training[i].rank[0].settle,screen[i].settle);
 const selector=fit(screen);
 const chosen=selector.alternatives.at(-1);
 const policy={settle:screen[0].settle,settleAlt:screen[1].settle,settleOther:screen[2].settle,settleTree:chosen.tree};
 const finalists=screen.map(({stats,features,...v})=>v);
 write('training.json',{training,finalists,selector,proposals:144,rollouts:864,shortlist:18*bench.length,
   screening:3*suite.length,policy});
 write('policy.json',policy);
 console.log('Selection',JSON.stringify(finalists),JSON.stringify(chosen));
}

// 32 new speed schedules, each paired on four surfaces. The same schedule
// is always assigned to one worker regardless of the controller.
const NEW=6943185;
const settings=({margin,wheel,phase,forecast,...c})=>c;
function trials(){
 const sets={fresh:[],phaseFresh:prior.map(settings)};
 for(const [key,group] of Object.entries(old))if(group.rows&&key!=='fresh')sets[key]=group.rows.map(settings);
 rng=NEW;
 for(let i=0;i<32;i++){
   const low=.36+.06*u(),high=.67+.18*u(),offset=-.19+.38*u();
   const speed=.55+.09*u(),end=.45+.09*u(),start=2.55+1.2*u(),duration=.78+1.12*u();
   for(const mu of [null,low,'smooth','patch'])sets.fresh.push({speed,end,start,duration,mu,low,high,offset});
 }
 return sets;
}
const cases=trials();
const all=Object.entries(cases).flatMap(([g,rows])=>rows.map((c,i)=>({g,i,c})));
const archived=({g,i})=>old[g==='phaseFresh'?'fresh':g].rows[i].phase;
const live=()=>JSON.parse(readFileSync(new URL('./results/grip_settle_web/policy.json',import.meta.url)));
function checkDeployment(){
 assert.deepEqual(params.gripSettle,live());
 assert.equal(new Navigator(params).grip.constructor.name,'Settle');
 assert.equal(new Navigator({...params,gripSettle:undefined}).grip.constructor.name,'Phase');
}
if(mode==='pair'){
 checkDeployment();
 const [p,n]=shard.split('/').map(Number);
 const rows=[];
 for(const [j,t] of all.entries()){
   if(j%n!==p)continue;
   const {g,i,c}=t;
   const phase=g==='fresh'?run(c,undefined):archived(t);
   const settle=run(c,params.gripSettle);
   if(!(c.end<c.speed)){
     const {recovery,...unchanged}=settle;
     assert.deepEqual(unchanged,phase);
     assert.equal(recovery.entries,0);
   }
   rows.push({g,i,phase,settle});
   if(rows.length%24===0){
     console.log(p,rows.length,rows.filter(r=>!r.settle.passed).map(r=>r.g+'-'+r.i).join(','));
     write('pair'+p+'.json',rows);
   }
 }
 write('pair'+p+'.json',rows);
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
function compare(rows,names=['phase','settle']){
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
   const common=group.filter(c=>c.phase.passed&&c.settle.passed);
   const same=common.flatMap(c=>c.phase.stages.flatMap((s,j)=>{
     const next=c.settle.stages[j];
     return s.active&&next.active?[next.upwardNs-s.upwardNs]:[];
   }));
   batches.push([sum(group.map(c=>c.settle.passed-c.phase.passed)),
      sum(group.map(c=>(c.settle.passed&&c.settle.active===4)-(c.phase.passed&&c.phase.active===4))),
      sum(common.map(c=>c.settle.rmse-c.phase.rmse)),common.length,
      sum(common.map(c=>c.settle.upwardNs-c.phase.upwardNs)),sum(same),same.length]);
 }
 const distribution=[[],[],[],[],[]],m=batches.length;
 for(let t=0;t<draws;t++){
    const a=Array(7).fill(0);
    for(let j=0;j<m;j++){
      state=(Math.imul(1664525,state)+1013904223)>>>0;
      const r=batches[Math.floor(m*state/4294967296)];
      for(let k=0;k<a.length;k++)a[k]+=r[k];
    }
    for(let k=0;k<2;k++)distribution[k].push(100*a[k]/rows.length);
    if(a[3]){
      distribution[2].push(a[2]/a[3]);
      distribution[3].push(a[4]/a[3]);
    }
    if(a[6])distribution[4].push(a[5]/a[6]);
 }
 const ci=values=>{
   values.sort((a,b)=>a-b);
   return [.025,.975].map(q=>round(values[Math.floor(values.length*q)]));
 };
 return {seed,draws,curves:m,passedPP:ci(distribution[0]),allActivePP:ci(distribution[1]),
    commonRMSE:ci(distribution[2]),commonNs:ci(distribution[3]),sharedMeanNs:ci(distribution[4])};
}

function recoveryStats(rows,key){
 const episodes=rows.map(c=>c[key].recovery);
 const keys=['window','on','changes','exits','entries','reentries','rebound','postN','forced'];
 for(const d of episodes){
   assert.ok(keys.every(k=>Number.isInteger(d[k])&&d[k]>=0));
   assert.ok(d.entries>=d.reentries&&d.entries>=d.exits+d.forced&&d.entries<=d.exits+d.forced+1);
   assert.ok(d.on<=d.window&&d.changes<=d.window);
 }
 const totals=Object.fromEntries(keys.map(k=>[k,sum(episodes.map(t=>t[k]))]));
 const count=k=>episodes.filter(t=>t[k]>0).length;
 return {...totals,entered:count('entries'),reentered:count('reentries'),exited:count('exits'),changed:count('changes'),
  postChange:totals.postN?round(sum(episodes.map(t=>t.postLoad))/totals.postN):null};
}
function summary(rows){
 return {...compare(rows),recovery:recoveryStats(rows,'settle')};
}
function bySurface(rows){
 const result={};
 for(const [key,test] of Object.entries({normal:c=>c.mu===null,low:c=>typeof c.mu==='number',
    smooth:c=>c.mu==='smooth',patch:c=>c.mu==='patch',moving:c=>typeof c.mu==='string'}))
  result[key]=summary(rows.filter(test));
 return result;
}
if(mode==='merge'){
 checkDeployment();
 const records=seeds.flatMap(s=>read('pair'+(s-1)));
 const pool=new Map(records.map(r=>[r.g+'-'+r.i,r]));
 assert.equal(pool.size,all.length);
 assert.equal(records.length,all.length);
 const result={seed:NEW};
 for(const [group,settings] of Object.entries(cases)){
   const rows=settings.map((c,i)=>{
     const {phase,settle}=pool.get(group+'-'+i);
     if(group!=='fresh')assert.deepEqual(phase,archived({g:group,i}));
     return {...c,phase,settle};
   });
   result[group]={rows,stats:summary(rows)};
 }
 const archive=Object.keys(cases).filter(g=>g!=='fresh').flatMap(g=>result[g].rows);
 const ramps=[...groups.map(g=>g==='fresh'?'phaseFresh':g).flatMap(g=>result[g].rows),
                ...result.changes.rows.filter(c=>c.speed>c.end)];
 result.archive=summary(archive);
 result.historical=summary(ramps);
 result.intervals=intervals(result.fresh.rows);
 result.bySurface=bySurface(result.fresh.rows);
 const training=read('training');
 const selection=training.selector.alternatives.at(-1);
 assert.deepEqual(result.historical.failed,selection.failed);
 for(const k of ['rmse','active'])assert.equal(result.historical.settle[k],selection[k]);
 assert.equal(result.historical.settle.allActive,selection.full);
 assert.equal(result.historical.settle.upwardNs,selection.support);
 write('paired.json',result);
 for(const [k,g] of Object.entries({archive:result.archive,historical:result.historical,prior:result.phaseFresh.stats,
    fresh:result.fresh.stats,...result.bySurface})){
   console.log(k,[g.phase,g.settle].map(a=>[a.n,a.passed,a.allActive,a.matched.rmse,a.matched.upwardNs]),
     JSON.stringify(g.fixed),JSON.stringify(g.lost));
 }
}
const omissions=['hold','tail','rebound'];
// Time-align interventions at the first voluntary exit of the full policy.
// Exactly the same feedback and actions must have preceded that decision.
function traceRun(r,omit){
 const trace=[];
 const stats=run(r,params.gripSettle,omit,u=>trace.push([u.share,u.settleActive,u.settleExits,
   Math.min(u.frontContact,u.rearContact)]));
 const exit=trace.findIndex(t=>t[2]>0);
 return {trace,stats,exit};
}
function postExit(trace,exit){
 const window=trace.slice(exit+1,exit+11);
 return {ticks:window.length,loadTV:round(sum(window.map((row,j)=>Math.abs(row[0]-trace[exit+j][0])))),
   contact:rounded(window.map(row=>row[3])),resumed:window.some(row=>row[1])};
}
function aligned(windows){
 const complete=windows.filter(c=>['settle',...omissions].every(k=>c[k].ticks===10));
 const result={n:windows.length,complete:complete.length};
 for(const k of ['settle',...omissions]){
   result[k]={loadTV:rounded(complete.map(c=>c[k].loadTV)),contact:rounded(complete.map(c=>c[k].contact)),
     resumed:k==='hold'?null:complete.filter(c=>c[k].resumed).length};
 }
 return result;
}
if(mode==='ablate'){
 checkDeployment();
 const paired=read('paired'),examples=paired.fresh.rows;
 assert.ok(omissions.includes(shard));
 const rows=[],windows=[];
 for(const [i,r] of examples.entries()){
   if(r.settle.recovery.exits===0)rows.push(r.settle);
   else {
     const {stats,trace}=traceRun(r,shard);
     rows.push(stats);
     const start=trace.findIndex(t=>t[2]>0);
     // The hold ablation never exits. Keep its series for later alignment.
     const entry={i,trace:shard==='hold'?trace:null,start,atExit:start>=0?trace[start][0]:null,
       result:start>=0?postExit(trace,start):null};
     if(i%3===omissions.indexOf(shard)){
       const base=traceRun(r,undefined);
       assert.deepEqual(base.stats,r.settle);
       assert.ok(base.exit>=0);
       assert.deepEqual(trace.slice(0,base.exit),base.trace.slice(0,base.exit));
       entry.reference={exit:base.exit,share:base.trace[base.exit][0],result:postExit(base.trace,base.exit)};
     }
     windows.push(entry);
   }
   if(rows.length%32===0)console.log(shard,rows.length);
 }
 write(shard+'.json',{rows,windows});
}
if(mode==='contrast'){
 const source=read('paired').fresh.rows;
 const raw=omissions.map(k=>read(k));
 const controls=raw.map(r=>r.rows);
 const windows=raw[0].windows.map(({i},j)=>{
   const entries=raw.map(r=>r.windows[j]);
   const {exit,share,result}=entries.find(r=>r.reference).reference;
   const w={i,exit,settle:result};
   for(const [k,entry] of entries.entries()){
     assert.equal(i,entry.i);
     if(omissions[k]==='hold'){
       assert.equal(entry.trace[exit][0],share);
       w.hold={...postExit(entry.trace,exit),resumed:null};
     }else{
       assert.equal(entry.start,exit);
       assert.equal(entry.atExit,share);
       w[omissions[k]]=entry.result;
     }
   }
   return w;
 });
 const rows=source.map(({phase,settle,...setting},i)=>({...setting,phase,settle,
    ...Object.fromEntries(omissions.map((k,j)=>[k,controls[j][i]]))}));
 const names=['phase','settle',...omissions];
 const stats=compare(rows,names);
 const recovery=Object.fromEntries(names.slice(1).map(k=>[k,recoveryStats(rows,k)]));
 const reruns=rows.filter(c=>c.settle.recovery.exits>0).length;
 assert.equal(reruns,windows.length);
 write('ablation.json',{rows,stats,recovery,reruns,windows,aligned:aligned(windows)});
 for(const k of names){
   const m=stats[k];
   console.log(k,m.passed,m.allActive,m.matched.n,m.matched.rmse,m.matched.upwardNs,JSON.stringify(recovery[k]));
 }
}

if(mode==='smoke'){
 checkDeployment();
 const p=read('paired'),a=read('ablation'),t=read('training');
 assert.deepEqual(t.policy,params.gripSettle);
 assert.equal(p.seed,NEW);
 assert.deepEqual(p.intervals,intervals(p.fresh.rows));
 assert.deepEqual(p.bySurface,bySurface(p.fresh.rows));
 for(const {g,i,c} of all){
   const {phase,settle,...setting}=p[g].rows[i];
   assert.deepEqual(setting,c);
   if(g!=='fresh')assert.deepEqual(phase,archived({g,i}));
   if(!(c.end<c.speed)){
     const {recovery,...same}=settle;
     assert.deepEqual(same,phase);
     assert.equal(recovery.changes,0);
   }
 }
 for(const g of Object.keys(cases))assert.deepEqual(p[g].stats,summary(p[g].rows));
 assert.deepEqual(p.archive,summary(Object.keys(cases).filter(k=>k!=='fresh').flatMap(k=>p[k].rows)));
 const historical=[...groups.flatMap(g=>p[g==='fresh'?'phaseFresh':g].rows),
    ...p.changes.rows.filter(c=>c.speed>c.end)];
 assert.deepEqual(p.historical,summary(historical));
 assert.deepEqual(p.historical.failed,t.selector.alternatives.at(-1).failed);
 assert.deepEqual(a.rows.map(({hold,tail,rebound,...r})=>r),p.fresh.rows);
 assert.deepEqual(a.stats,compare(a.rows,['phase','settle',...omissions]));
 for(const k of ['settle',...omissions])assert.deepEqual(a.recovery[k],recoveryStats(a.rows,k));
 assert.deepEqual(a.aligned,aligned(a.windows));
 assert.ok(a.windows.every(w=>w.hold.resumed===null));
 assert.equal(a.reruns,a.windows.length);
 assert.equal(a.recovery.hold.exits,0);
 assert.equal(a.recovery.hold.reentries,0);
 for(const i of [14,25,31,85,120]){
   const c=p.phaseFresh.rows[i];
   assert.deepEqual(run(c,undefined),c.phase);
   assert.deepEqual(run(c,params.gripSettle),c.settle);
 }
 for(const c of [a.rows[3],a.rows[37],a.rows.find(c=>c.settle.recovery.reentries>0)]){
   assert.ok(c);
   assert.deepEqual(run(c,undefined),c.phase);
   assert.deepEqual(run(c,params.gripSettle),c.settle);
   for(const k of omissions)assert.deepEqual(run(c,params.gripSettle,k),c[k]);
 }
 const actor=new Navigator(params).grip;
 const proto=Object.getPrototypeOf(Object.getPrototypeOf(actor)),saved=proto.step;
 try{
   proto.step=()=>Array(6).fill(0);
   actor.settleTree=null;
   actor.settlePolicies=[initial];
   const surface={x:0,faces:[{x:.31,n:2,h:.08}]};
   const step=(tilt=0,axle=.5)=>actor.step({body:[.5,0,0,10*tilt,0],speed:.5},surface,null,[axle,axle]);
   actor.braking=1;
   actor.frontContact=actor.rearContact=1;
   actor.share=.4;
   actor.frontShare=.5;
   step(.46);
   assert.equal(actor.settleActive,true);
   assert.equal(actor.settleCapacity,1);
   step(.34,1.5);
   assert.equal(actor.settleCapacity,.5);
   assert.equal(actor.settleActive,true);
   for(let i=0;i<10;i++)step();
   assert.equal(actor.settleActive,false);
   assert.equal(actor.settleExits,1);
   assert.ok(actor.afterRelease>0);
   step(.46);
   assert.equal(actor.settleReentries,1);
   actor.braking=0;
   assert.deepEqual(step(),Array(6).fill(0));
   assert.equal(actor.settleForced,1);
   assert.equal(actor.afterRelease,0);
   actor.reset();
   assert.equal(actor.settleEntry,null);
   assert.equal(actor.settleEntries,0);
   assert.equal(actor.settleReady,0);
   assert.throws(()=>new Navigator({...params,gripSettle:{settle:[]}}),/Invalid recovery duration/);
 }finally{proto.step=saved}
 console.log('PASS',all.length,'paired trials, 25 live WASM replays, load transfer, release, re-entry and resets.');
}
