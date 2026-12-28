// Full-horizon outcomes on paired counterfactuals and fresh, from-rest WASM tests.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {stairRunner,compare,intervals} from './grip_web_rollout.mjs';
const [site,stage,out,part]=process.argv.slice(2);
assert.ok(site&&out&&['collect','extra','rank','freeze','pair','merge','neutral','control','smoke'].includes(stage));
if(['collect','extra','rank','pair','neutral'].includes(stage))assert.ok(['0','1','2'].includes(part));
const prev=JSON.parse(readFileSync(new URL('./results/grip_conditional_web/paired.json',import.meta.url)));
const read=file=>JSON.parse(readFileSync(resolve(out,file+'.json')));
const write=(file,data)=>writeFileSync(resolve(out,file+'.json'),JSON.stringify(data)+'\n');
const settings=({speed,end,start,duration,mu,low,high,offset})=>({speed,end,start,duration,mu,low,high,offset});
const old=prev.rows.slice(0,128);
const hard=prev.rows.filter(c=>!c.conditional.passed);
let seed=4871537;
const u=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)+.5)/4294967296;
const neighbour=c=>({...settings(c),start:c.start+.10*(u()-.5),duration:c.duration+.10*(u()-.5),
  speed:c.speed+.010*(u()-.5),end:c.end+.010*(u()-.5),mu:typeof c.mu==='number'?c.mu+.02*(u()-.5):c.mu,
  low:c.low+.014*(u()-.5)});
const train=[...old,...hard.filter(c=>!old.includes(c)),...hard.map(neighbour),...hard.map(neighbour)];
const split=train.length;
train.push(...prev.rows.slice(128).filter(c=>c.conditional.passed));
const sum=v=>v.reduce((a,b)=>a+b,0);
const count=events=>[sum(events.flat().map(a=>a.upward)),events.flat().filter(a=>a.active).length];
const round=x=>Math.round(x*1e4)/1e4;
let samples,points;
function probe({ticks,sim,nav,events,edges,exit,course,restore,advance}){
 const g=nav.grip;
 if(!points.includes(g.conditionalAge))return;
 const arms=[];
 const [before,active]=count(events);
 let x,policy;
 for(let a=0;a<3;a++){
   if(a)restore();
   const original=g.select;
   g.select=function(features){
     const chosen=original.call(this,features);
     if(!a)policy=chosen;
     assert.equal(chosen,policy);
     return chosen-chosen%3+a;
   };
   let period=0,slip=0,tilt=0,debt=0,squared=0,peak=0,state='',command;
   const snapshots=[];
   function snapshot(){
     const [amount,air]=count(events);
     return {period,state,rmse:Math.sqrt(squared/period),debt,reverse:slip,tilt:Math.sqrt(tilt/period),
       peak,upward:amount-before,air:air-active};
   }
   for(let j=0;ticks+j<2250;j++){
     const cmd=advance(j);
     if(!j){
       delete g.select;
       if(!g.conditionalX){assert.equal(a,0);return}
       const inputs=[...g.conditionalX,Number(policy>=3),...g.values];
       if(!a)x=inputs;
       assert.deepEqual(inputs,x);
       command=g.queue.slice();
     }
     period++;
     const v=sim.d.qvel[0],error=cmd-v;
     slip+=Math.max(-v,0)*.02;
     debt+=error*.02;
     squared+=error**2;
     tilt+=sim.pitch**2;
     peak=Math.max(peak,Math.abs(sim.pitch));
     if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9))state='fallen';
     else if(sim.d.qpos[0]<-2.4||Math.abs(sim.d.qpos[1])>course.width/2-.32)state='boundary';
     else if(sim.d.qpos[0]>=exit+.10)state='finish';
     if(period===20||period===60)snapshots.push(snapshot());
     if(state)break;
   }
   if(!state)state='timeout';
   const {x:edge,top}=edges.at(-1);
   const passed=state==='finish'&&events.flat().every(e=>e.crossed)&&sim.wheels.every(w=>
      sim.d.geom_xpos[w*3]-sim.m.geom_size[w*3]>=edge&&sim.d.geom_xpos[w*3+2]>top);
   const full={...snapshot(),passed,active:events.filter(r=>r.every(e=>e.active&&e.crossed)).length,
     totalNs:round(count(events)[0])};
   arms.push({command,short:snapshots[0]??full,medium:snapshots[1]??full,full});
 }
 for(let a=1;a<3;a++)for(const j of [0,1,3,4])assert.equal(arms[a].command[j],arms[0].command[j]);
 samples.push({ticks,x,policy,arms});
}
function sample(run,params,index){
 const c=train[index];
 samples=[];
 // Earlier, middle and late recovery cells. Never choose a decision
 // by looking at its subsequent outcome or the time of the next fall.
 points=[1+10*(index%3),31+10*((index*7)%4),71+10*((index*13)%5)];
 const result=run(c,params.gripConditional);
 if(c.conditional)assert.deepEqual(result,c.conditional);
 for(const s of samples){
   const f=s.arms[s.policy%3].full;
   assert.deepEqual([s.ticks+f.period,f.state,f.passed,f.active,f.totalNs],
     [result.ticks,result.state,result.passed,result.active,result.upwardNs]);
 }
 return {index,c:settings(c),samples};
}
if(stage==='collect'||stage==='extra'){
 const {run,params}=await stairRunner(site,'pair',{effect:true,conditional:true,fork:probe});
 const output=[];
 for(const [index] of train.entries())if(index%3===Number(part)&&(stage==='collect'?index<split:index>=split)){
   output.push(sample(run,params,index));
   if(output.length%5===0)console.log(index,output.length,sum(output.map(t=>t.samples.length)),new Date());
 }
 write((stage==='collect'?'labels':'extra')+part,output);
}

function suite(state,n){
 seed=state;
 const cases=[];
 for(let i=0;i<n;i++){
   const low=.36+.06*u(),high=.67+.18*u(),offset=-.19+.38*u();
   const speed=.55+.09*u(),end=.45+.09*u(),start=2.55+1.2*u(),duration=.78+1.12*u();
   for(const mu of [null,low,'smooth','patch'])cases.push({speed,end,start,duration,mu,low,high,offset});
 }
 return cases;
}
const valid=suite(5460918,16);
const fresh=suite(8236151,32);
const seen=new Set(train.map(c=>c.speed));
assert.ok(valid.every(c=>!seen.has(c.speed)));
valid.forEach(c=>seen.add(c.speed));
assert.ok(fresh.every(c=>!seen.has(c.speed)));
const candidates=[[.25,.35,.40],[.50,.25,.25],[.10,.20,.70]].flatMap(weights=>
   [0,.05,.12,.20].map(margin=>({weights,margin})));
const oldBase={effect:true,conditional:true,horizon:true};
function assess(run,c,weights){
 const actions=[0,0,0];
 const stats=run(c,weights,null,g=>{
   if(g.conditionalX)actions[g.allocation%3]++;
 });
 return {...stats,actions};
}
function grade(rows){
 const ok=rows.filter(r=>r.passed);
 const decisions=sum(rows.map(r=>sum(r.actions)));
 const rear=sum(rows.map(r=>r.actions[2]))/decisions;
 const score=sum(ok.map(r=>18*(r.active===4)+6*r.active-.115*r.upwardNs-235*r.rmse-.15*r.peak))-4*rows.length*rear;
 return {passed:ok.length,allActive:ok.filter(r=>r.active===4).length,rear,score,
         rmse:sum(ok.map(r=>r.rmse))/ok.length,edge:sum(ok.map(r=>r.upwardNs))/ok.length};
}
if(stage==='rank'){
 const {run}=await stairRunner(site,'rank',oldBase);
 const heads=read('heads');
 const reports=[];
 for(const [i,candidate] of candidates.entries())if(i%3===Number(part)){
   const rows=valid.map(c=>assess(run,c,{horizon:{...heads,...candidate}}));
   const stats=grade(rows);
   console.log(i,candidate,stats,new Date());
   reports.push({i,...candidate,stats,rows:rows.map(r=>[r.passed,r.active,r.rmse,r.upwardNs,r.peak,r.actions])});
   write('rank'+part,reports);
 }
}
if(stage==='freeze'){
 const results=[0,1,2].flatMap(k=>read('rank'+k)).sort((a,b)=>b.stats.passed-a.stats.passed||b.stats.score-a.stats.score);
 assert.equal(new Set(results.map(c=>c.i)).size,candidates.length);
 const {weights,margin,stats}=results[0];
 console.log('Selected',weights,margin,stats);
 write('policy',{horizon:{...read('heads'),weights,margin}});
 write('selection',{valid,results});
}

// Keep the original gain threshold, leg action and every observation. Only
// the horizon weights change for the short-only control.
const tests=[...fresh,...old,...hard.filter(c=>!old.includes(c))];
const modes=['conditional','horizon'];
const archived=c=>({...c.conditional,actions:[0,1,2].map(j=>c.actions[j]+c.actions[j+3])});
const shorten=policy=>({horizon:{...policy.horizon,weights:[1,0,0]}});
if(stage==='pair'){
 const {run,params,Navigator}=await stairRunner(site,'pair',oldBase);
 const policy=read('policy');
 assert.deepEqual(params.gripHorizon,policy);
 assert.equal(new Navigator(params).grip.constructor.name,'Effect');
 assert.equal(new Navigator({...params,conditionalEnabled:true}).grip.constructor.name,'Conditional');
 assert.equal(new Navigator({...params,horizonEnabled:true}).grip.constructor.name,'Horizon');
 const records=[];
 for(const [i,c] of tests.entries())if(i%3===Number(part)){
   const horizon=assess(run,c,policy);
   const conditional=c.conditional?archived(c):assess(run,c,undefined);
   const short=i<fresh.length?assess(run,c,shorten(policy)):null;
   records.push({i,...settings(c),conditional,horizon,short});
   if(records.length%12===0)console.log(i,records.length,new Date());
 }
 write('pair'+part,records);
}

function summarize(rows,names=modes){
 const summary=compare(rows,names);
 for(const name of names){
   const actions=[0,1,2].map(j=>sum(rows.map(r=>r[name].actions[j])));
   summary[name].choices=actions;
   summary[name].rearRatio=actions[2]/sum(actions);
 }
 return summary;
}
function report(rows){
 const independent=rows.slice(0,128);
 const history=rows.slice(128,256);
 return {
   history:summarize(history),hard:summarize(rows.slice(128).filter(r=>!r.conditional.passed)),
   fresh:summarize(independent),ci:intervals(independent,...modes),
   ablation:summarize(independent,['conditional','short','horizon']),
   ablationCI:intervals(independent,'short','horizon'),
   surface:Object.fromEntries(['normal','low','smooth','patch'].map((name,i)=>
     [name,summarize(independent.filter((_,j)=>j%4===i))])),
   moving:summarize(independent.filter(r=>typeof r.mu==='string')),
   rows
 };
}
function check(rows){
 assert.equal(rows.length,tests.length);
 for(const [i,c] of tests.entries()){
   assert.equal(rows[i].i,i);
   assert.deepEqual(settings(rows[i]),settings(c));
   if(c.conditional)assert.deepEqual(rows[i].conditional,archived(c));
   if(i<fresh.length)assert.ok(rows[i].short);
 }
}
if(stage==='merge'){
 const rows=[0,1,2].flatMap(k=>read('pair'+k)).sort((a,b)=>a.i-b.i);
 check(rows);
 const result=report(rows);
 write('paired',result);
 for(const [name,s] of Object.entries({fresh:result.fresh,history:result.history,hard:result.hard,
           ...result.surface,moving:result.moving,ablation:result.ablation})){
   console.log(name);
   for(const k of ['conditional','short','horizon'])if(s[k]){
     const a=s[k];
     console.log(k,a.n,a.passed,a.allActive,a.matched.n,a.matched.rmse,a.matched.upwardNs,a.choices,round(a.rearRatio));
   }
 }
 console.log('HZ fixes',result.history.fixed,'lost',result.history.lost,'CI',result.ci);
}
// After the first blind comparison, test whether always keeping the
// original axle request explains the results. The policy remains frozen.
const neutral=policy=>({horizon:{...policy.horizon,margin:1}});
if(stage==='neutral'){
 const {run,params}=await stairRunner(site,'pair',oldBase);
 assert.deepEqual(params.gripHorizon,read('policy'));
 const records=[];
 for(const [i,c] of fresh.entries())if(i%3===Number(part)){
   const result=assess(run,c,neutral(params.gripHorizon));
   assert.equal(result.actions[1]+result.actions[2],0);
   records.push({i,c,result});
 }
 write('neutral'+part,records);
}
function control(records,paired){
 assert.equal(records.length,fresh.length);
 const trials=records.map(({i,c,result},j)=>{
   assert.equal(i,j);
   assert.deepEqual(c,fresh[i]);
   const row=paired.rows[i];
   assert.deepEqual(settings(row),c);
   assert.equal(result.actions[1]+result.actions[2],0);
   if(!row.horizon.actions[1]&&!row.horizon.actions[2])assert.deepEqual(result,row.horizon);
   return {...row,neutral:result};
 });
 return {records,matched:summarize(trials,['neutral','horizon']),ci:intervals(trials,'neutral','horizon')};
}
if(stage==='control'){
 const records=[0,1,2].flatMap(i=>read('neutral'+i)).sort((a,b)=>a.i-b.i);
 const result=control(records,read('paired'));
 write('control',result);
 console.log(result.matched,result.ci);
}
if(stage==='smoke'){
 const {run,params,Navigator}=await stairRunner(site,'smoke',oldBase);
 const policy=read('policy');
 assert.deepEqual(params.gripHorizon,policy);
 const selected=read('selection');
 assert.deepEqual(selected.valid,valid);
 const winner=selected.results[0];
 for(const k of ['weights','margin'])assert.deepEqual(winner[k],policy.horizon[k]);
 assert.ok(winner.weights.every(v=>v>0));
 const archive=read('paired');
 const extra=read('control');
 assert.deepEqual(extra,control(extra.records,archive));
 check(archive.rows);
 assert.deepEqual(archive,report(archive.rows));
 const training=read('training');
 assert.equal(training.trajectories,train.length);
 assert.equal(training.branches,3*training.decisions);
 assert.deepEqual(training.trials.map(t=>t.c),JSON.parse(JSON.stringify(train.map(settings))));
 const original=await stairRunner(site,'pair',{effect:true,conditional:true,fork:probe});
 for(const index of [0,5,75,97,125,150,201]){
   const trace=sample(original.run,original.params,index);
   const preset=training.presets.find(t=>t.index===index);
   if(preset)assert.deepEqual(JSON.parse(JSON.stringify(trace)),preset);
   assert.deepEqual(trace.samples.map(s=>s.ticks),training.trials[index].rows.map(r=>r.ticks));
   for(const [j,s] of trace.samples.entries()){
     const t=training.trials[index].rows[j];
     assert.equal(s.policy,t.policy);
     assert.deepEqual(s.arms.map(r=>r.full.state),t.final);
     for(const a of s.arms){
       assert.ok(a.short.period<=20&&a.medium.period<=60);
       assert.ok(a.short.period===20||a.short.state);
       assert.ok(a.medium.period===60||a.medium.state);
       assert.ok(a.full.period>=a.medium.period&&a.full.state);
     }
   }
 }
 for(const i of [0,1,2,3]){
   const c=archive.rows[i];
   assert.deepEqual(assess(run,c,undefined),c.conditional);
   assert.deepEqual(assess(run,c,policy),c.horizon);
   assert.deepEqual(assess(run,c,shorten(policy)),c.short);
   assert.deepEqual(assess(run,c,neutral(policy)),extra.records[i].result);
   const m=assess(run,valid[i],policy);
   assert.deepEqual([m.passed,m.active,m.rmse,m.upwardNs,m.peak,m.actions],winner.rows[i]);
 }
 const construct=horizon=>new Navigator({...params,horizonEnabled:true,gripHorizon:{horizon}}).grip;
 for(const changes of [{heads:[[0]]},{margin:NaN},{weights:[0,0,0]},{weights:[-1,1,1]}])
   assert.throws(()=>construct({...policy.horizon,...changes}),/Invalid multi-horizon/);
 const actor=construct({version:1,weights:[.2,.2,.6],margin:0,heads:[[1],[0],[1],[0],[0],[1]]});
 assert.equal(actor.select(Array(22).fill(0))%3,2);
 assert.deepEqual(actor.horizons,[-1,-1,1]);
 actor.reset();
 assert.equal(actor.horizons,null);
 console.log('PASS',tests.length,'paired cases, three windows, independent replays and control routing');
}
