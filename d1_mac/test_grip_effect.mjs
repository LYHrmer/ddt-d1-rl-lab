// From-rest paired trials with browser MuJoCo and independent braking curves.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {stairRunner,compare,intervals,recoveryStats} from './grip_web_rollout.mjs';

const [dir,mode='smoke',out='d1_mac/results/grip_effect_web',shard]=process.argv.slice(2);
assert.ok(dir&&['train','rank','freeze','pair','merge','ablate','contrast','smoke'].includes(mode));
const {run,params,Navigator}=await stairRunner(dir,mode,{effect:true});
const old=JSON.parse(readFileSync(new URL('./results/grip_settle_web/paired.json',import.meta.url)));
const round=v=>v==null?null:Math.round(v*10000)/10000;
const sum=a=>a.reduce((x,y)=>x+y,0);
const avg=a=>a.length?sum(a)/a.length:null;
const rounded=a=>round(avg(a));
const write=(file,data)=>writeFileSync(resolve(out,file+'.json'),JSON.stringify(data)+'\n');
const read=file=>JSON.parse(readFileSync(resolve(out,file+'.json')));
const seed=Number(shard),seeds=[1,2,3];
let rng=87611+seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const prior=old.fresh.rows;
const settings=({settle,phase,...c})=>c;
const hard=prior.filter(c=>!c.settle.passed);
const weak=prior.filter(c=>c.settle.passed&&c.settle.active<4);
const safe=prior.filter(c=>c.settle.passed&&c.settle.active===4);
assert.equal(hard.length,3);
const guards=[prior[1],prior[101],...[25,31,85,120].map(i=>old.phaseFresh.rows[i])];
const lost=old.reserveFresh.rows[37];
assert.ok(!lost.settle.passed);
const neighbor=c=>({...settings(c),speed:c.speed+.012*(u()-.5),end:c.end+.012*(u()-.5),
  start:c.start+.12*(u()-.5),duration:c.duration+.10*(u()-.5),
  mu:c.mu===null?null:c.mu+.018*(u()-.5)});
const score=r=>!r.passed?-230+3*r.active-.12*r.peak:
  18*(r.active===4)+7*r.active-.122*r.upwardNs-.17*r.peak-5*(!r.speedOK)
  -255*r.rmse-48*r.p95-.10*r.reserveCost-.11*r.loadTV-.3*r.recovery.reentries-.006*r.recovery.on;
const initial=[.7,.9,.55,.6,.115,0,.07,0,.48,.18,0,.23,.20,0,0,0,0,0];
const dims=[.54,.54,.51,.4,.125,.135,.15,.15,.32,.34,.36,.41,.50,.4,.024,.065,.024,.065];
const bound=(x,j)=>Math.min(initial[j]+2.6*dims[j],Math.max(initial[j]-2.6*dims[j],x));
const sample=(cases,effect)=>cases.map(c=>{
  const r=run(c,{effect});
  return [r.passed?r.active:-1,round(score(r)),r.rmse,r.upwardNs,r.recovery.reentries,r.recovery.exits,r.peak];
});
if(mode==='train'){
 assert.ok(seeds.includes(seed));
 const epochs=[];
 let mean=initial;
 let sd=dims.map(d=>d*[0,1,.64,.31][seed]);
 for(let j=0;j<6;j++){
   const batch=[];
   const cases=[...hard,neighbor(hard[(j+seed)%3]),weak[(j*5+seed)%weak.length],
     j%2?guards[(j+seed)%guards.length]:safe[(j*11+seed)%safe.length]];
   for(let i=0;i<8;i++){
     const effect=mean.map((v,k)=>bound(v+(i?sd[k]*normal():0),k));
     const stats=sample(cases,effect);
     const values=stats.map(s=>s[1]);
     batch.push({effect,fitness:avg(values)+.11*Math.min(...values),stats});
   }
   batch.sort((a,b)=>b.fitness-a.fitness);
   const elite=batch.slice(0,3);
   mean=mean.map((v,k)=>.23*v+.77*avg(elite.map(e=>e.effect[k])));
   sd=sd.map((v,k)=>Math.max(.1*dims[k],.33*v+.67*Math.sqrt(avg(elite.map(e=>(e.effect[k]-mean[k])**2)))));
   epochs.push({cases:cases.map(settings),batch});
   console.log(seed,j,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats.map(x=>x[0])),new Date());
   write('train'+seed,{seed,epochs});
 }
}
const bench=[...new Set([...hard,...guards,lost,...weak.filter((_,i)=>!(i%3)),...safe.filter((_,i)=>!(i%11)),
  ...[6,30,57,59,61].map(i=>old.marginFresh.rows[i])])];
const dev=[...new Set([...prior,...old.phaseFresh.rows,lost,
  ...['jointFresh','reserveFresh','axleFresh','marginFresh'].flatMap(k=>old[k].rows.filter((_,i)=>i%7===0))])];
function assess(cases,effect){
 const stats=sample(cases,effect);
 const ok=stats.filter(s=>s[0]>=0);
 const rescued=hard.filter(c=>stats[cases.indexOf(c)][0]>=0).length;
 const protectedCount=guards.filter(c=>stats[cases.indexOf(c)][0]>=0).length;
 const full=ok.filter(s=>s[0]===4).length;
 const value=sum(stats.map(s=>s[1]))+12*full+440*rescued+270*protectedCount-270*(cases.length-ok.length);
 return {effect,n:cases.length,passed:ok.length,rescued,protectedCount,full,
   rmse:rounded(ok.map(s=>s[2])),support:rounded(ok.map(s=>s[3])),value:round(value)};
}
const rank=(a,b)=>b.value-a.value;
if(mode==='rank'){
 assert.ok(seeds.includes(seed));
 const {epochs}=read('train'+seed);
 assert.equal(epochs.length,6);
 const shortlist=epochs.map(e=>assess(bench,e.batch[0].effect)).sort(rank);
 console.log('short',JSON.stringify(shortlist[0]),new Date());
 const result=assess(dev,shortlist[0].effect);
 console.log('dev',JSON.stringify(result),new Date());
 write('rank'+seed,{shortlist,result});
}
if(mode==='freeze'){
 const training=seeds.map(k=>({...read('train'+k),...read('rank'+k)}));
 const best=training.map(t=>t.result).sort(rank)[0];
 const policy={effect:best.effect};
 write('training',{training,proposals:144,episodes:864,screen:bench.map(settings),dev:dev.map(settings),policy});
 write('policy',policy);
 console.log(best);
}

// Independent command curves on four surfaces. No trial metadata is sent to the actor.
const NEW=18490277;
function trials(){
 const sets={fresh:[],settleFresh:prior.map(settings)};
 for(const [g,data] of Object.entries(old))
   if(g!=='fresh'&&data.rows)sets[g]=data.rows.map(settings);
 rng=NEW;
 for(let j=0;j<32;j++){
   const low=.36+.06*u(),high=.67+.18*u(),offset=-.19+.38*u();
   const speed=.55+.09*u(),end=.45+.09*u(),start=2.55+1.2*u(),duration=.78+1.12*u();
   for(const mu of [null,low,'smooth','patch'])sets.fresh.push({speed,end,start,duration,mu,low,high,offset});
 }
 const known=new Set(Object.values(sets).slice(1).flat().map(c=>c.speed));
 assert.ok(sets.fresh.every(c=>!known.has(c.speed)));
 return sets;
}
const cases=trials();
const all=Object.entries(cases).flatMap(([g,rows])=>rows.map((c,i)=>({g,i,c})));
const archived=({g,i})=>old[g==='settleFresh'?'fresh':g].rows[i].settle;
function checkDeployment(){
 assert.deepEqual(params.gripEffect,read('policy'));
 assert.deepEqual(params.gripSettle,JSON.parse(readFileSync(new URL('./results/grip_settle_web/policy.json',import.meta.url))));
 assert.equal(new Navigator(params).grip.constructor.name,'Effect');
 assert.equal(new Navigator({...params,gripEffect:undefined}).grip.constructor.name,'Settle');
}
if(mode==='pair'){
 checkDeployment();
 assert.ok(seeds.includes(seed));
 const rows=[];
 for(const [j,t] of all.entries()){
   if(j%3!==seed-1)continue;
   const {g,i,c}=t;
   const settle=g==='fresh'?run(c,undefined):archived(t);
   const effect=run(c,params.gripEffect);
   if(!(c.end<c.speed))assert.deepEqual(effect,settle);
   rows.push({g,i,settle,effect});
   if(rows.length%24===0){
     console.log(seed,rows.length,rows.filter(r=>!r.effect.passed).map(r=>r.g+'-'+r.i).join(','),new Date());
     write('pair'+seed,rows);
   }
 }
 write('pair'+seed,rows);
}
const names=['settle','effect'];
const stats=rows=>({...compare(rows,names),recovery:Object.fromEntries(names.map(k=>[k,recoveryStats(rows,k)]))});
function summaries(data){
 const archive=Object.keys(cases).filter(g=>g!=='fresh').flatMap(g=>data[g].rows);
 const fresh=data.fresh.rows;
 const bySurface={};
 for(const [key,test] of Object.entries({normal:c=>c.mu===null,low:c=>typeof c.mu==='number',
    smooth:c=>c.mu==='smooth',patch:c=>c.mu==='patch',moving:c=>typeof c.mu==='string'}))
   bySurface[key]=stats(fresh.filter(test));
 return {archive:stats(archive),historical:stats(archive.filter(c=>c.end<c.speed)),
    bySurface,intervals:intervals(fresh,...names)};
}
if(mode==='merge'){
 checkDeployment();
 const records=seeds.flatMap(s=>read('pair'+s));
 const pool=new Map(records.map(r=>[r.g+'-'+r.i,r]));
 assert.equal(pool.size,all.length);
 assert.equal(records.length,all.length);
 const result={seed:NEW};
 for(const [group,data] of Object.entries(cases)){
   const rows=data.map((c,i)=>{
     const {settle,effect}=pool.get(group+'-'+i);
     if(group!=='fresh')assert.deepEqual(settle,archived({g:group,i}));
     return {...c,settle,effect};
   });
   result[group]={rows,stats:stats(rows)};
 }
 Object.assign(result,summaries(result));
 write('paired',result);
 for(const [k,g] of Object.entries({archive:result.archive,historical:result.historical,prior:result.settleFresh.stats,
    fresh:result.fresh.stats,...result.bySurface})){
   console.log(k,[g.settle,g.effect].map(a=>[a.n,a.passed,a.allActive,a.matched.rmse,a.matched.upwardNs]),
     JSON.stringify(g.fixed),JSON.stringify(g.lost));
 }
}

// Independent component removals, replayed from rest after policy freeze.
const removals=['history','timing','actions'];
// A diagnostic only. For one rotating surface per independent command,
// compare the full policy with temporarily withdrawing just the new action.
// Never use simulator positions, outcomes or future samples to choose a tick.
function branch(c,start=-1){
 const trace=[];
 const result=run(c,params.gripEffect,undefined,(u,step)=>{
   const t=trace.length;
   trace.push({...step,active:u.settleActive,ready:u.effectHistory.length===8,
     score:u.effectValue,gain:u.effectGain,lag:u.effectLag});
   if(t+1===start)u.effectAblate='actions';
   if(t+1===start+8&&start>=0)u.effectAblate=undefined;
 });
 return {trace,result};
}
function probeWindow(trace,start){
 const x=trace.slice(start,start+8);
 if(x.length!==8)return null;
 return {mm:round(1000*(x.at(-1).x-x[0].x0)),error:round(Math.sqrt(avg(x.map(t=>t.error**2)))),
   peakDeg:round(Math.max(...x.map(t=>Math.abs(t.pitch)*180/Math.PI)))};
}
function probe(c,index){
 const full=branch(c);
 assert.deepEqual(full.result,c.effect);
 const trials=[];
 for(const polarity of [-1,1]){
   const t=full.trace.findIndex(d=>d.active&&d.ready&&polarity*d.score>=.20);
   if(t<0)continue;
   const base=branch(c,t);
   assert.deepEqual(base.trace.slice(0,t),full.trace.slice(0,t));
   for(const k of ['x0','score','lag'])assert.equal(base.trace[t][k],full.trace[t][k]);
   const s=full.trace[t];
   trials.push({polarity,t,score:round(s.score),gain:round(s.gain),
     priorAction:probeWindow(base.trace,t),full:probeWindow(full.trace,t)});
 }
 return {index,trials};
}
function auditProbes(probes){
 const groups={};
 for(const [name,sign] of [['negative',-1],['positive',1]]){
   const windows=probes.flatMap(p=>p.trials).filter(s=>s.polarity===sign);
   const valid=windows.filter(s=>s.full&&s.priorAction);
   const mean=k=>Object.fromEntries(['mm','error','peakDeg'].map(f=>[f,rounded(valid.map(r=>r[k][f]))]));
   groups[name]={windows:windows.length,complete:valid.length,
     gain:rounded(valid.map(c=>c.gain)),priorAction:mean('priorAction'),full:mean('full')};
 }
 return groups;
}
if(mode==='ablate'){
 checkDeployment();
 assert.ok(removals.includes(shard));
 const rows=[];
 for(const c of cases.fresh){
   rows.push(run(c,params.gripEffect,shard));
   if(rows.length%32===0)console.log(shard,rows.length,new Date());
 }
 const examples=read('paired').fresh.rows;
 const probes=[];
 for(let i=removals.indexOf(shard);i<32;i+=3){
   const index=4*i+i%4;
   probes.push(probe(examples[index],index));
 }
 write(shard,{rows,probes});
}
const arms=[...names,...removals];
function contrasts(rows){
 return {stats:compare(rows,arms),recovery:Object.fromEntries(arms.map(k=>[k,recoveryStats(rows,k)]))};
}
if(mode==='contrast'){
 const paired=read('paired').fresh.rows;
 const raw=removals.map(k=>read(k));
 const control=raw.map(c=>c.rows);
 const probes=raw.flatMap(c=>c.probes).sort((a,b)=>a.index-b.index);
 assert.equal(probes.length,32);
 assert.ok(control.every(r=>r.length===paired.length));
 const rows=paired.map((c,i)=>({...c,...Object.fromEntries(removals.map((k,j)=>[k,control[j][i]]))}));
 const result=contrasts(rows);
 write('ablation',{rows,...result,probes,diagnostics:auditProbes(probes)});
 console.log('Probe',JSON.stringify(auditProbes(probes)));
 for(const k of arms){
   const g=result.stats[k];
   console.log(k,g.passed,g.allActive,g.matched.n,g.matched.rmse,g.matched.upwardNs,JSON.stringify(result.recovery[k]));
 }
}
if(mode==='smoke'){
 checkDeployment();
 const p=read('paired'),a=read('ablation'),t=read('training');
 assert.deepEqual(t.policy,params.gripEffect);
 assert.equal(p.seed,NEW);
 assert.deepEqual(t.dev,dev.map(settings));
 assert.deepEqual(t.screen,bench.map(settings));
 // Check that the winning cached-prefix screen reproduces from rest.
 const archive=Object.keys(cases).filter(g=>g!=='fresh').flatMap(g=>p[g].rows);
 const winner=t.training.map(s=>s.result).sort(rank)[0];
 const subset=dev.map(c=>{
   const rows=archive.filter(r=>Object.entries(settings(c)).every(([k,v])=>v===r[k]));
   assert.equal(rows.length,1);
   return rows[0].effect;
 });
 const ok=subset.filter(r=>r.passed);
 assert.equal(ok.length,winner.passed);
 assert.equal(ok.filter(r=>r.active===4).length,winner.full);
 assert.equal(rounded(ok.map(r=>r.rmse)),winner.rmse);
 assert.equal(rounded(ok.map(r=>r.upwardNs)),winner.support);
 for(const {g,i,c} of all){
   const {settle,effect,...setting}=p[g].rows[i];
   assert.deepEqual(setting,c);
   if(g!=='fresh')assert.deepEqual(settle,archived({g,i}));
   if(!(c.end<c.speed))assert.deepEqual(effect,settle);
 }
 for(const [key,v] of Object.entries(summaries(p)))assert.deepEqual(p[key],v);
 for(const g of Object.keys(cases))assert.deepEqual(p[g].stats,stats(p[g].rows));
 assert.deepEqual(a.rows.map(({history,timing,actions,...r})=>r),p.fresh.rows);
 const {rows,probes,diagnostics,...summary}=a;
 assert.deepEqual(probes.map(p=>p.index),Array.from({length:32},(_,i)=>4*i+i%4));
 assert.deepEqual(diagnostics,auditProbes(probes));
 assert.deepEqual(summary,contrasts(rows));
 for(const i of [1,65,85,96,101]){
   const c=p.settleFresh.rows[i];
   assert.deepEqual(run(c,undefined),c.settle);
   assert.deepEqual(run(c,params.gripEffect),c.effect);
 }
 for(const i of [0,1,2,3]){
   const c=a.rows[i];
   assert.deepEqual(run(c,undefined),c.settle);
   assert.deepEqual(run(c,params.gripEffect),c.effect);
   for(const k of removals)assert.deepEqual(run(c,params.gripEffect,k),c[k]);
 }
 const actor=new Navigator(params).grip;
 let active=0,history=0;
 run(p.settleFresh.rows[65],params.gripEffect,undefined,v=>{
   assert.ok(v.effectHistory.length<=8);
   assert.ok(Math.abs(v.effectValue)<=1&&Number.isFinite(v.effectLag));
   assert.ok(v.effectGain>=0&&v.effectGain<=1.5);
   if(!v.settleWindow)assert.equal(v.effectHistory.length,0);
   history+=v.effectHistory.length===8;
   active+=v.effectGain>0;
 });
 assert.ok(active&&history);
 assert.throws(()=>new Navigator({...params,gripEffect:{effect:[]}}),/Invalid recovery effectiveness/);
 // Same contact force, then increasing tilt and a sustained speed loss.
 for(const removal of [undefined,...removals]){
   actor.reset();
   actor.effectAblate=removal;
   actor.share=.48;
   actor.settleActive=true;
   let initial;
   for(let i=0;i<12;i++){
     const demand=actor.reassess(.2,{body:[.50,0,0,i*.1],speed:i<4?.50:.33},.3,1,1);
     const v=[0,.1,.2,0,.1,.2];
     actor.revise(v,{z:1,front:1,rear:.5,cf:.8,cr:.2,f:.8,r:.1,err:.4,bias:.1,lean:-.1});
     if(!i)initial=actor.effectValue;
     assert.ok(v.every(Number.isFinite));
     if(removal==='timing')assert.equal(demand,.2);
     if(removal==='history')assert.equal(actor.effectValue,0);
     if(removal==='actions')assert.deepEqual(v,[0,.1,.2,0,.1,.2]);
   }
   assert.equal(actor.effectHistory.length,8);
   assert.ok(Math.abs(actor.effectLag-.0272)<1e-10);
   if(!removal)assert.ok(actor.effectValue<initial);
 }
 actor.reset();
 assert.equal(actor.effectLag,0);
 assert.equal(actor.effectHistory.length,0);
 console.log('PASS',all.length,'paired trials, 31 live WASM replays, effectiveness and history resets.');
}
