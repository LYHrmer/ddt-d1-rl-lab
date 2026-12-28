// Full-horizon outcomes on paired counterfactuals and fresh, from-rest WASM tests.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {stairRunner,compare,intervals} from './grip_web_rollout.mjs';
const [site,stage,out,part]=process.argv.slice(2);
assert.ok(site&&out&&['collect','rank','freeze','pair','merge','smoke'].includes(stage));
if(['collect','rank','pair'].includes(stage))assert.ok(['0','1','2'].includes(part));
const prev=JSON.parse(readFileSync(new URL('./results/grip_chain_web/paired.json',import.meta.url)));
const read=file=>JSON.parse(readFileSync(resolve(out,file+'.json')));
const write=(file,data)=>writeFileSync(resolve(out,file+'.json'),JSON.stringify(data)+'\n');
const settings=({speed,end,start,duration,mu,low,high,offset})=>({speed,end,start,duration,mu,low,high,offset});
const old=prev.rows.slice(0,128);
const hard=prev.rows.filter(c=>!c.chain.passed);
let seed=810136;
const u=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)+.5)/4294967296;
const neighbour=c=>({...settings(c),start:c.start+.10*(u()-.5),duration:c.duration+.10*(u()-.5),
  speed:c.speed+.010*(u()-.5),end:c.end+.010*(u()-.5),mu:typeof c.mu==='number'?c.mu+.02*(u()-.5):c.mu,
  low:c.low+.014*(u()-.5)});
const train=[...old,...hard.filter(c=>!old.includes(c)),...hard.map(neighbour),...hard.map(neighbour),...hard.map(neighbour),...hard.map(neighbour)];
const sum=v=>v.reduce((a,b)=>a+b,0);
const count=events=>[sum(events.flat().map(a=>a.upward)),events.flat().filter(a=>a.active).length];
const round=x=>Math.round(x*1e4)/1e4;
// Change the requested motor vector for one 200 ms slot, then return to Chain.
// The 4-D experiment includes original, neutral and six random interventions.
const limits=[1,1,.35,.35],Z=[0,0,0,0];
function alternatives(index,ticks){
 seed=9736031+index*2311+ticks;
 const uniform=()=>limits.map(v=>v*(2*u()-1));
 const a=uniform(),b=uniform(),jitter=uniform();
 return [null,Z,a,a.map(x=>-x),b,b.map(x=>-x),
   jitter.map((x,i)=>i<2?x:0),jitter.map((x,i)=>i<2?0:x)];
}
let trial;
let samples,points;
function probe({ticks,sim,nav,events,edges,exit,course,restore,impulse,advance}){
 const g=nav.grip;
 if(!points.includes(g.conditionalAge))return;
 const arms=[],plans=alternatives(trial,ticks);
 const [before,active]=count(events),startForce=impulse.slice();
 let x,policy;
 const age=g.conditionalAge;
 for(let a=0;a<plans.length;a++){
   if(a)restore();
   const original=sim.step;
   let pulses=0;
   sim.step=function(action){
     const valid=period<10&&g.conditionalAge===age+period+1;
     if(valid)pulses++;
     if(valid&&a)action.driveBias=plans[a];
     return original.call(this,action);
   };
   let period=0,slip=0,tilt=0,debt=0,squared=0,peak=0,state='',command;
   const snapshots=[];
   function snapshot(){
     const [amount,air]=count(events);
     return {period,state,rmse:Math.sqrt(squared/period),debt,reverse:slip,tilt:Math.sqrt(tilt/period),
       peak,upward:amount-before,air:air-active,traction:impulse.map((v,i)=>v-startForce[i])};
   }
   for(let j=0;ticks+j<2250;j++){
     const cmd=advance(j);
     if(!j){
       if(!g.conditionalX){delete sim.step;assert.equal(a,0);return}
       policy=g.allocation;
       const inputs=[...g.conditionalX,Number(policy>=3),...g.values,...g.blendWeights,...g.tractionValues,...(g.direct??Z),g.slot,g.chainValue,g.frontPrediction];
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
     if(period===10||period===20||period===30)snapshots.push(snapshot());
     if(state)break;
   }
   delete sim.step;
   if(!state)state='timeout';
   const {x:edge,top}=edges.at(-1);
   const passed=state==='finish'&&events.flat().every(e=>e.crossed)&&sim.wheels.every(w=>
      sim.d.geom_xpos[w*3]-sim.m.geom_size[w*3]>=edge&&sim.d.geom_xpos[w*3+2]>top);
   const full={...snapshot(),passed,active:events.filter(r=>r.every(e=>e.active&&e.crossed)).length,
     totalNs:round(count(events)[0])};
   arms.push({action:plans[a]??x.slice(31,35),command,pulses,short:snapshots[0]??full,medium:snapshots[1]??full,third:snapshots[2]??full,full});
 }
 for(let a=1;a<plans.length;a++)for(const j of [0,1,3,4])assert.equal(arms[a].command[j],arms[0].command[j]);
 samples.push({ticks,x,policy,arms});
}
function sample(run,params,index){
 trial=index;
 const c=train[index];
 samples=[];
 // Earlier, middle and late recovery cells. Never choose a decision
 // by looking at its subsequent outcome or the time of the next fall.
 points=(c.chain?.passed===false||!c.chain)?[1,21,41,61,81,101]:[1+10*(index%5),51+10*(index%6)];
 const {traction,...result}=run(c,params.gripChain);
 if(c.chain){
   const {actions,gate,sequences,forecast,traction:region,...prior}=c.chain;
   assert.deepEqual(result,prior);
 }
 for(const s of samples){
   const f=s.arms[0].full;
   assert.deepEqual([s.ticks+f.period,f.state,f.passed,f.active,f.totalNs],
     [result.ticks,result.state,result.passed,result.active,result.upwardNs]);
 }
 return {index,c:settings(c),samples,traction};
}
if(stage==='collect'){
 const {run,params}=await stairRunner(site,'pair',{effect:true,conditional:true,horizon:true,blend:true,chain:true,traction:true,effective:true,fork:probe});
 const output=[];
 for(const [index] of train.entries())if(index%3===Number(part)){
   output.push(sample(run,params,index));
   if(output.length%5===0)console.log(index,output.length,sum(output.map(t=>t.samples.length)),new Date());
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
const valid=suite(519574,10);
const fresh=suite(9504920,32);
const seen=new Set([...train,...prev.rows].map(c=>c.speed));
assert.ok(valid.every(c=>!seen.has(c.speed)));
valid.forEach(c=>seen.add(c.speed));
assert.ok(fresh.every(c=>!seen.has(c.speed)));
const candidates=[.025,.12,.45].flatMap(trust=>[
 {trust,ridge:.03,risk:.5,gain:.08},
 {trust,ridge:.12,risk:1.1,gain:.24},
 {trust,ridge:.22,risk:.3,gain:.4}
]);
const base={effect:true,conditional:true,horizon:true,blend:true,chain:true,delta:true,traction:'region',effective:true};
const share=t=>t[1]/Math.max(1e-9,t[0]+t[1]);
const average=v=>v.length?sum(v)/v.length:null;
function assess(run,c,weights){
 const actions=[],forecast=[];
 let last=0,pending=[];
 const stats=run(c,weights,null,(g,d)=>{
   if(g.deltaStarted){
     const vector=g.direct;
     assert.ok(vector.every((v,j)=>Math.abs(v)<=limits[j]));
     actions.push(vector);
     pending.push({ticks:0,start:last,p:g.deltaFront,sigma:g.tractionStd});
   }
   if(!d.inside)pending=[];
   for(const r of pending)if(++r.ticks===10)
     forecast.push([r.p,r.sigma,d.usable-r.start]);
   last=d.usable;
   pending=pending.filter(r=>r.ticks<10);
 });
 return {...stats,actions,forecast};
}
function grade(rows){
 const ok=rows.filter(r=>r.passed);
 const score=sum(ok.map(r=>27*(r.active===4)+7*r.active-.23*r.upwardNs-220*r.rmse-.2*r.peak
       -85*share(r.traction)-.15*r.traction[4]+.12*r.traction[7]));
 return {passed:ok.length,allActive:ok.filter(r=>r.active===4).length,
   rearShare:average(ok.map(r=>share(r.traction))),score,
   rmse:average(ok.map(r=>r.rmse)),edge:average(ok.map(r=>r.upwardNs))};
}
const compact=r=>[r.passed,r.active,r.rmse,r.upwardNs,r.peak,r.traction.map(round)];
if(stage==='rank'){
 const {run}=await stairRunner(site,'rank',base);
 const heads=read('heads');
 const reports=[];
 for(const [i,candidate] of candidates.entries())if(i%3===Number(part)){
   const rows=[...valid,...hard].map(c=>assess(run,c,{delta:{...heads,...candidate}}));
   const stats=grade(rows.slice(0,valid.length)),history=grade(rows.slice(valid.length));
   console.log(i,stats.passed,stats.allActive,stats.edge,history.passed,new Date());
   reports.push({i,candidate,stats,history,rows:rows.map(compact)});
   write('rank'+part,reports);
 }
}
if(stage==='freeze'){
 const utility=t=>t.stats.score+37*t.history.passed+12*t.history.allActive;
 const results=[0,1,2].flatMap(k=>read('rank'+k)).sort((a,b)=>
   b.stats.passed-a.stats.passed||utility(b)-utility(a)||a.i-b.i);
 assert.equal(new Set(results.map(c=>c.i)).size,candidates.length);
 const {candidate,stats,history}=results[0];
 console.log('Selected',candidate,stats,history);
 const winner=results[0].rows.slice(valid.length).map(([ok,active],i)=>[hard[i].i,ok,active]);
 console.log(winner);
 write('policy',{delta:{...read('heads'),...candidate}});
 write('selection',{valid,history:hard.map(settings),results});
}
const tests=[...fresh,...old,...hard.filter(c=>!old.includes(c))];
const modes=['chain','delta'];
const allModes=['chain','riskFree','noForecast','coarse','delta'];
const controls=policy=>({
 riskFree:{delta:{...policy.delta,risk:0}},
 noForecast:{delta:{...policy.delta,gain:0}},
 coarse:{delta:{...policy.delta,coarse:true}}
});
if(stage==='pair'){
 const {run,params,Navigator}=await stairRunner(site,'pair',base);
 const policy=read('policy');
 assert.deepEqual(params.gripDelta,policy);
 for(const [key,name] of [['deltaEnabled','Delta'],['chainEnabled','Chain'],['blendEnabled','Blend']])
   assert.equal(new Navigator({...params,[key]:true}).grip.constructor.name,name);
 const records=[];
 for(const [i,c] of tests.entries())if(i%3===Number(part)){
   const chain=assess(run,c,undefined),delta=assess(run,c,policy);
   const variants=i<fresh.length?Object.fromEntries(Object.entries(controls(policy)).map(([name,p])=>
     [name,assess(run,c,p)])):{};
   records.push({i,...settings(c),chain,delta,...variants});
   if(records.length%8===0)console.log(i,records.length,new Date());
 }
 write('pair'+part,records);
}

function predictions(rows,mean){
 const errors=rows.map(([p,,y])=>y-p);
 const sigma=rows.map(([,s])=>s);
 if(!errors.length)return null;
 const ordered=rows.slice().sort((a,b)=>a[1]-b[1]);
 const middle=Math.floor(ordered.length/2);
 const mae=x=>average(x.map(([p,,y])=>Math.abs(y-p)));
 return {n:rows.length,prediction:average(rows.map(r=>r[0])),observed:average(rows.map(r=>r[2])),
   rmse:Math.sqrt(average(errors.map(v=>v*v))),constant:Math.sqrt(average(rows.map(r=>(r[2]-mean)**2))),
   meanSigma:average(sigma),coverage1:average(errors.map((v,i)=>Number(Math.abs(v)<sigma[i]))),
   coverage2:average(errors.map((v,i)=>Number(Math.abs(v)<2*sigma[i]))),
   lowSigmaMAE:mae(ordered.slice(0,middle)),highSigmaMAE:mae(ordered.slice(middle))};
}
function summarize(rows,names=modes){
 const summary=compare(rows,names);
 const common=rows.filter(r=>names.every(k=>r[k].passed));
 for(const name of names){
   const g=summary[name];
   if(name!=='chain'){
     const vectors=rows.flatMap(r=>r[name].actions);
     g.actions=vectors.length;
     g.unique=new Set(vectors.map(v=>JSON.stringify(v.map(round)))).size;
     g.meanAbs=limits.map((_,i)=>average(vectors.map(v=>Math.abs(v[i]))));
     g.predictions=predictions(rows.flatMap(r=>r[name].forecast),read('policy').delta.mean);
   }
   if(common.length){
     const impulses=common.map(r=>r[name].traction);
     g.tractionMean=impulses[0].map((_,j)=>average(impulses.map(t=>t[j])));
     g.rearShare=average(impulses.map(share));
   }
 }
 return summary;
}
function forceInterval(rows,measure=share,scale=100){
 seed=7741984;
 const values=[];
 for(let i=0;i<5000;i++){
   let count=0,deltaSum=0;
   for(let j=0;j<rows.length/4;j++){
     const index=4*Math.floor(u()*rows.length/4);
     for(const {chain,delta} of rows.slice(index,index+4)){
       if(chain.passed&&delta.passed){
         deltaSum+=measure(delta.traction)-measure(chain.traction);
         count++;
       }
     }
   }
   if(count)values.push(scale*deltaSum/count);
 }
 values.sort((a,b)=>a-b);
 return [.025,.975].map(q=>round(values[Math.floor(q*values.length)]));
}
function report(rows){
 const independent=rows.slice(0,128),history=rows.slice(128,256);
 return {
   history:summarize(history),hard:summarize(rows.slice(128).filter(r=>!r.chain.passed)),
   fresh:summarize(independent),ci:{...intervals(independent,...modes),rearSharePP:forceInterval(independent),
    frontNs:forceInterval(independent,t=>t[0],1),rearNs:forceInterval(independent,t=>t[1],1),
    usableNs:forceInterval(independent,t=>t[7],1)},
   ablation:summarize(independent,allModes),
   surface:Object.fromEntries(['normal','low','smooth','patch'].map((name,i)=>
     [name,summarize(independent.filter((_,j)=>j%4===i))])),
   moving:summarize(independent.filter(r=>typeof r.mu==='string')),rows
 };
}
function check(rows){
 assert.equal(rows.length,tests.length);
 for(const [i,c] of tests.entries()){
   assert.equal(rows[i].i,i);
   assert.deepEqual(settings(rows[i]),settings(c));
   if(c.chain){
     const {forecast,actions,...actual}=rows[i].chain;
     const {forecast:priorForecast,actions:priorActions,sequences,gate,...previous}=c.chain;
     assert.deepEqual(actual,previous);
   }
   for(const k of i<fresh.length?allModes:modes){
     const f=rows[i][k].traction;
     assert.ok(f.length===8&&f.every(v=>Number.isFinite(v)&&v>=0));
     assert.ok(f[7]<=f[0]+1e-9&&f[7]>=f[0]-f[4]-1e-9);
     const g=rows[i][k];
     for(const [p,s,y] of g.forecast)assert.ok(p>=0&&s>0&&y>=0&&Number.isFinite(p+s+y));
     for(const a of g.actions)assert.ok(a.length===4&&a.every((v,j)=>Math.abs(v)<=limits[j]));
     if(k==='coarse')for(const a of g.actions)
       assert.ok(a.every((v,j)=>Number.isInteger(2*v/limits[j])));
     assert.ok(f[4]<=Math.min(f[0]+f[1],f[2]+f[3])+1e-9);
   }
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
   for(const k of allModes)if(s[k]?.matched){
     const a=s[k];
     console.log(k,a.passed,a.allActive,a.matched.n,a.matched.rmse,a.matched.upwardNs,
         round(a.rearShare??0),a.tractionMean?.filter((_,i)=>i<2||i===7).map(round));
   }
 }
 console.log('Predictions',result.fresh.delta.predictions);
 console.log('AD fixes',result.history.fixed,'lost',result.history.lost,'CI',result.ci);
}
if(stage==='smoke'){
 const {run,params,Navigator}=await stairRunner(site,'smoke',base);
 const policy=read('policy');
 assert.deepEqual(params.gripDelta,policy);
 const selected=read('selection');
 assert.deepEqual(selected.valid,valid);
 const winner=selected.results[0];
 for(const k of ['trust','risk','gain','ridge'])assert.deepEqual(winner.candidate[k],policy.delta[k]);
 const archive=read('paired');
 check(archive.rows);
 assert.deepEqual(archive,report(archive.rows));
 const training=read('training');
 assert.equal(training.trajectories,train.length);
 assert.equal(training.branches,8*training.decisions);
 assert.deepEqual(training.trials.map(t=>t.c),JSON.parse(JSON.stringify(train.map(settings))));
 const original=await stairRunner(site,'pair',{...base,delta:false,traction:true,fork:probe});
 for(const index of [28,41,60,99]){
   const trace=sample(original.run,original.params,index);
   assert.deepEqual(trace.samples.map(s=>s.ticks),training.trials[index].rows.map(r=>r.ticks));
   for(const [j,s] of trace.samples.entries()){
     const t=training.trials[index].rows[j];
     // JSON writes −0 as 0. Keep exact equality for every nonzero component.
     assert.deepEqual(s.x.map(v=>v===0?0:v),t.x);
     assert.deepEqual(s.arms.map(r=>r.action),t.actions);
     assert.deepEqual(s.arms.map(r=>r.short.traction[7]),t.actual);
     assert.deepEqual(s.arms.map(r=>r.full.passed),t.passed);
     assert.ok(s.arms.every(a=>a.pulses<=10));
   }
 }
 for(const i of [0,1,2,3]){
   const c=archive.rows[i];
   for(const [name,p] of Object.entries({chain:undefined,delta:policy,...controls(policy)}))
     // Compare in the same JSON representation, including signed zero.
     assert.deepEqual(JSON.parse(JSON.stringify(assess(run,c,p))),c[name]);
   assert.deepEqual(JSON.parse(JSON.stringify(compact(assess(run,valid[i],policy)))),winner.rows[i]);
 }
 const construct=changes=>new Navigator({...params,deltaEnabled:true,
       gripDelta:{delta:{...policy.delta,...changes}}}).grip;
 for(const changes of [{nets:[]},{sigma:NaN},{trust:-1},{scale:[]},{center:Array(38).fill(Infinity)}])
   assert.throws(()=>construct(changes),/Invalid continuous motor/);
 // With feedforward reward and origin cost removed, increased uncertainty
 // must draw the exact quadratic optimum back towards the Chain action.
 const trusted=construct({risk:0,gain:0,ridge:0});
 const cautious=construct({risk:4,gain:0,ridge:0});
 function actionShift(g,x){
   Object.assign(g,{conditionalX:x.slice(0,22),allocation:x[22]*3,values:x.slice(23,26),
      blendWeights:x.slice(26,29),tractionValues:x.slice(29,31),direct:x.slice(31,35),
      slot:x[35],chainValue:x[36],frontPrediction:x[37]});
   g.optimize();
   assert.ok(g.deltaValue>=-1e-9&&g.deltaFront>=0&&g.tractionStd>0);
   return sum(g.deltaAction.map((v,i)=>((v-g.direct[i])/limits[i])**2));
 }
 let shrunk=0;
 for(const {rows} of training.trials)for(const {x} of rows){
   const d=actionShift(trusted,x),e=actionShift(cautious,x);
   assert.ok(e<=d+1e-9);
   if(e<d-1e-6)shrunk++;
 }
 assert.ok(shrunk>training.decisions/2);
 const actor=construct({});
 actor.direct=actor.deltaAction=[0,0,0,0];
 actor.tractionStd=1;
 actor.reset();
 assert.equal(actor.direct,null);
 assert.equal(actor.deltaAction,null);
 assert.equal(actor.tractionStd,null);
 assert.ok(archive.fresh.delta.unique>100);
 console.log('PASS',tests.length,'paired cases, matched interventions, continuous actions and traction uncertainty');
}
