// Conditional action regression targets and independent paired WASM trials.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {stairRunner,compare,intervals} from './grip_web_rollout.mjs';
const [site,stage,out,part]=process.argv.slice(2);
assert.ok(site&&out&&['collect','rank','freeze','pair','merge','smoke'].includes(stage));
if(['collect','rank','pair'].includes(stage))assert.ok(['0','1','2'].includes(part));
const prior=JSON.parse(readFileSync(new URL('./results/grip_effect_web/paired.json', import.meta.url)));
const read=file=>JSON.parse(readFileSync(resolve(out,file+'.json')));
const write=(file,data)=>writeFileSync(resolve(out,file+'.json'),JSON.stringify(data)+'\n');
const blank={conditional:{version:1,heads:Array.from({length:5},()=>[0]),pose:0,drive:0}};
const settings=({speed,end,start,duration,mu,low,high,offset})=>({speed,end,start,duration,mu,low,high,offset});
const old=prior.fresh.rows;
const history=Object.values(prior).flatMap(q=>q?.rows||[]);
const hard=history.filter(c=>!c.effect.passed);
let seed=19998267;
const u=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)+.5)/4294967296;
const neighbour=c=>({...settings(c),start:c.start+.12*(u()-.5),duration:c.duration+.11*(u()-.5),
  speed:c.speed+.012*(u()-.5),end:c.end+.012*(u()-.5),mu:typeof c.mu==='number'?c.mu+.02*(u()-.5):c.mu,
  low:c.low==null?undefined:c.low+.014*(u()-.5)});
const train=[...old,...hard.filter(c=>!old.includes(c)),...hard.map(neighbour)];
const sum=v=>v.reduce((a,b)=>a+b,0);
const counts=events=>[sum(events.flat().map(a=>a.upward)),events.flat().filter(a=>a.active).length];
let samples;
function probe({ticks,sim,nav,events,exit,restore,advance}){
 const arms=[],g=nav.grip;
 const [before,active]=counts(events);
 let x;
 for(let a=0;a<6;a++){
   if(a)restore();
   let period=0,failed=false,slip=0,tilt=0,debt=0,rmse=0,peak=0,command;
   g.select=()=>a;
   for(let j=0;j<20;j++){
     const cmd=advance(j);
     if(j===0){
       delete g.select;
       if(!g.conditionalX){assert.equal(a,0);return}
       if(!a)x=g.conditionalX.slice();
       assert.deepEqual(g.conditionalX,x);
       command=g.queue.slice();
     }
     period++;
     const v=sim.d.qvel[0],error=cmd-v;
     slip+=Math.max(-v,0)*.02;
     debt+=error*.02;
     rmse+=error*error;
     tilt+=sim.pitch**2;
     peak=Math.max(peak,Math.abs(sim.pitch));
     if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9)){failed=true;break}
     if(sim.d.qpos[0]>=exit+.10)return;
   }
   const [amount,air]=counts(events);
   arms.push({period,failed,command,rmse:Math.sqrt(rmse/period),debt,reverse:slip,tilt:Math.sqrt(tilt/period),
     peak,upward:amount-before,air:air-active});
 }
 for(let a=0;a<6;a++)for(let j=0;j<6;j++)
   assert.equal(arms[a].command[j],arms[j%3===2?a%3:a-a%3].command[j]);
 samples.push({ticks,x,arms});
}
if(stage==='collect'){
 const {run}=await stairRunner(site,'collect',{effect:true,conditional:true,fork:probe});
 const output=[];
 for(const [index,c] of train.entries()){
   if(index%3!==Number(part))continue;
   samples=[];
   const result=run(c,blank);
   if(c.effect)assert.deepEqual(result,c.effect);
   output.push({index,c:settings(c),samples});
   if(output.length%6===0)console.log(index,output.length,sum(output.map(t=>t.samples.length)),new Date());
 }
 write('labels'+part,output);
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
const valid=suite(1822776,12);
const fresh=suite(9242334,32);
const used=new Set([...history,...train].map(c=>c.speed));
assert.ok(valid.every(c=>!used.has(c.speed)));
valid.forEach(c=>used.add(c.speed));
assert.ok(fresh.every(c=>!used.has(c.speed)));
const candidates=[[0,0],[.05,0],[0,.05],[.05,.05],[.12,.05],[.05,.12],[.18,.1],[.12,.2],[.24,.24]];
const utility=r=>r.passed?18*(r.active===4)+6*r.active-.115*r.upwardNs-235*r.rmse-.15*r.peak:-250;
function grade(rows){
 const ok=rows.filter(r=>r.passed);
 return {passed:ok.length,allActive:ok.filter(r=>r.active===4).length,
         score:sum(rows.map(utility)),rmse:sum(ok.map(r=>r.rmse))/ok.length,
         edge:sum(ok.map(r=>r.upwardNs))/ok.length};
}
if(stage==='rank'){
 const {run}=await stairRunner(site,'rank',{effect:true,conditional:true});
 const heads=read('heads');
 const reports=[];
 for(const [i,[pose,drive]] of candidates.entries())if(i%3===Number(part)){
   const rows=valid.map(c=>run(c,{conditional:{...heads,pose,drive}}));
   const stats=grade(rows);
   console.log(i,pose,drive,stats,new Date());
   reports.push({i,pose,drive,stats,rows:rows.map(r=>[r.passed,r.active,r.rmse,r.upwardNs,r.peak])});
   write('rank'+part,reports);
 }
}
if(stage==='freeze'){
 const results=[0,1,2].flatMap(k=>read('rank'+k)).sort((a,b)=>b.stats.passed-a.stats.passed||b.stats.score-a.stats.score);
 assert.equal(new Set(results.map(c=>c.i)).size,candidates.length);
 const {pose,drive,stats}=results[0];
 console.log('Selected',pose,drive,stats);
 write('policy',{conditional:{...read('heads'),pose,drive}});
 write('selection',{valid,results});
}

// Repeat from rest using published weights. The ablation always queries
// the original-leg value row, even when the actor changes the leg response.
const tests=[...fresh,...old,...hard.filter(c=>!old.includes(c))];
const tuples=['effect','conditional'];
if(stage==='pair'){
 const {run,params,Navigator}=await stairRunner(site,'pair',{effect:true,conditional:true});
 const policy=read('policy');
 assert.deepEqual(params.gripConditional,policy);
 assert.equal(new Navigator(params).grip.constructor.name,'Effect');
 assert.equal(new Navigator({...params,conditionalEnabled:true}).grip.constructor.name,'Conditional');
 const [p,f,r]=policy.conditional.heads;
 const baseline={conditional:{...policy.conditional,heads:[p,f,r,f,r]}};
 const records=[];
 for(const [i,c] of tests.entries()){
   if(i%3!==Number(part))continue;
   const actions=Array(6).fill(0);
   const conditional=run(c,policy,null,g=>{if(g.conditionalX)actions[g.allocation]++});
   const effect=c.effect??run(c);
   const ablation=i<fresh.length?run(c,baseline):null;
   records.push({i,...settings(c),actions,conditional,effect,ablation});
   if(records.length%12===0)console.log(i,records.length,new Date());
 }
 write('pair'+part,records);
}

function summarize(rows){
 const matched=compare(rows,tuples);
 const actions=Array.from({length:6},(_,i)=>sum(rows.map(r=>r.actions[i])));
 return {...matched,actions};
}
function report(rows){
 const sample=rows.slice(0,128);
 const history=rows.slice(128,256);
 return {
   history:summarize(history),hard:summarize(rows.slice(128).filter(r=>!r.effect.passed)),
   fresh:summarize(sample),ci:intervals(sample,...tuples),
   ablation:compare(sample,['effect','ablation','conditional']),
   ablationCI:intervals(sample,'ablation','conditional'),
   surface:Object.fromEntries(['normal','low','smooth','patch'].map((name,i)=>
     [name,summarize(sample.filter((_,j)=>j%4===i))])),
   rows
 };
}
function check(rows){
 assert.equal(rows.length,tests.length);
 for(const [i,c] of tests.entries()){
   assert.equal(rows[i].i,i);
   assert.deepEqual(settings(rows[i]),settings(c));
   if(c.effect)assert.deepEqual(rows[i].effect,c.effect);
   if(i<fresh.length)assert.ok(rows[i].ablation);
 }
}
if(stage==='merge'){
 const rows=[0,1,2].flatMap(k=>read('pair'+k)).sort((a,b)=>a.i-b.i);
 check(rows);
 const result=report(rows);
 write('paired',result);
 for(const [name,s] of Object.entries({fresh:result.fresh,history:result.history,hard:result.hard,
           ...result.surface,ablation:result.ablation})){
    console.log(name,s.actions);
    for(const k of ['effect','ablation','conditional'])if(s[k]){
      const a=s[k];
      console.log(k,a.n,a.passed,a.allActive,a.matched.n,a.matched.rmse,a.matched.upwardNs);
    }
 }
 console.log('CQ fixes',result.history.fixed,'lost',result.history.lost,'CI',result.ci);
}
if(stage==='smoke'){
 const {run,params,Navigator}=await stairRunner(site,'smoke',{effect:true,conditional:true});
 const policy=read('policy');
 assert.deepEqual(params.gripConditional,policy);
 const selected=read('selection');
 assert.deepEqual(selected.valid,valid);
 const winner=selected.results[0];
 for(const k of ['pose','drive'])assert.equal(winner[k],policy.conditional[k]);
 const archive=read('paired');
 check(archive.rows);
 assert.deepEqual(archive,report(archive.rows));
 const training=read('training');
 assert.equal(training.trials,train.length);
 assert.equal(training.branches,6*training.decisions);
 assert.deepEqual(training.inputs,JSON.parse(JSON.stringify(train.map(settings))));
 const frozen=await stairRunner(site,'collect',{effect:true,conditional:true,fork:probe});
 for(const index of [0,155]){
   samples=[];
   frozen.run(train[index],blank);
   // JSON serialises signed zero as zero. Compare the round-tripped observations.
   if(index===155){
     const points=samples.filter(s=>new Set(s.arms.map(a=>a.failed)).size>1);
     assert.deepEqual(JSON.parse(JSON.stringify(points)),training.terminalExamples);
   }
 }
 for(const i of [0,1,2,3]){
   const c=archive.rows[i];
   assert.deepEqual(run(c),c.effect);
   assert.deepEqual(run(c,policy),c.conditional);
   const m=run(valid[i],policy);
   assert.deepEqual([m.passed,m.active,m.rmse,m.upwardNs,m.peak],winner.rows[i]);
 }
 const construct=conditional=>new Navigator({...params,conditionalEnabled:true,gripConditional:{conditional}}).grip;
 assert.throws(()=>construct({...policy.conditional,heads:[[0]]}),/Invalid conditional/);
 assert.throws(()=>construct({...policy.conditional,heads:[[NaN],[0],[0],[0],[0]]}),/Invalid conditional/);
 for(const pose of [-1,1]){
   const g=construct({version:1,pose:0,drive:0,heads:[[pose],[1],[0],[0],[1]]});
   assert.equal(g.select([]),pose<0?1:5);
   g.reset();
   assert.equal(g.allocation,0);
   assert.equal(g.values,null);
 }
 console.log('PASS',tests.length,'paired tests, 12 from-rest replays and conditional table routing.');
}
