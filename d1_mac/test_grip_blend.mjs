// Full-horizon outcomes on paired counterfactuals and fresh, from-rest WASM tests.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {stairRunner,compare,intervals} from './grip_web_rollout.mjs';
const [site,stage,out,part]=process.argv.slice(2);
assert.ok(site&&out&&['collect','extra','rank','freeze','pair','merge','smoke'].includes(stage));
if(['collect','extra','rank','pair'].includes(stage))assert.ok(['0','1','2'].includes(part));
const prev=JSON.parse(readFileSync(new URL('./results/grip_horizon_web/paired.json',import.meta.url)));
const read=file=>JSON.parse(readFileSync(resolve(out,file+'.json')));
const write=(file,data)=>writeFileSync(resolve(out,file+'.json'),JSON.stringify(data)+'\n');
const settings=({speed,end,start,duration,mu,low,high,offset})=>({speed,end,start,duration,mu,low,high,offset});
const old=prev.rows.slice(0,128);
const hard=prev.rows.filter(c=>!c.horizon.passed);
let seed=9085251;
const u=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)+.5)/4294967296;
const neighbour=c=>({...settings(c),start:c.start+.10*(u()-.5),duration:c.duration+.10*(u()-.5),
  speed:c.speed+.010*(u()-.5),end:c.end+.010*(u()-.5),mu:typeof c.mu==='number'?c.mu+.02*(u()-.5):c.mu,
  low:c.low+.014*(u()-.5)});
const train=[...old,...hard.filter(c=>!old.includes(c)),...hard.map(neighbour),...hard.map(neighbour),...hard.map(neighbour)];
const split=train.length;
train.push(...prev.rows.slice(128).filter(c=>c.horizon.passed));
const sum=v=>v.reduce((a,b)=>a+b,0);
const count=events=>[sum(events.flat().map(a=>a.upward)),events.flat().filter(a=>a.active).length];
const round=x=>Math.round(x*1e4)/1e4;
let samples,points;
function probe({ticks,sim,nav,events,edges,exit,course,restore,impulse,advance}){
 const g=nav.grip;
 if(!points.includes(g.conditionalAge))return;
 const arms=[];
 const [before,active]=count(events),startForce=impulse.slice();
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
       peak,upward:amount-before,air:air-active,traction:impulse.map((v,i)=>v-startForce[i])};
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
 const {traction,...result}=run(c,params.gripHorizon);
 if(c.horizon){
   const {actions,...prior}=c.horizon;
   assert.deepEqual(result,prior);
 }
 for(const s of samples){
   const f=s.arms[s.policy%3].full;
   assert.deepEqual([s.ticks+f.period,f.state,f.passed,f.active,f.totalNs],
     [result.ticks,result.state,result.passed,result.active,result.upwardNs]);
 }
 return {index,c:settings(c),samples,traction};
}
if(stage==='collect'||stage==='extra'){
 const {run,params}=await stairRunner(site,'pair',{effect:true,conditional:true,horizon:true,traction:true,fork:probe});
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
const valid=suite(2208373,12);
const fresh=suite(7481199,32);
const seen=new Set(train.map(c=>c.speed));
assert.ok(valid.every(c=>!seen.has(c.speed)));
valid.forEach(c=>seen.add(c.speed));
assert.ok(fresh.every(c=>!seen.has(c.speed)));
const candidates=[.6,1.4,2.2].flatMap(strength=>[.015,.06,.14].map(margin=>({strength,margin,force:.33})));
const base={effect:true,conditional:true,horizon:true,blend:true,traction:'region'};
function assess(run,c,weights){
 const actions=[0,0,0],gates=[];
 const stats=run(c,weights,null,g=>{
   if(!g.conditionalX)return;
   actions[g.allocation%3]++;
   if(g.blendWeights){
     assert.ok(Math.abs(sum(g.blendWeights)-1)<1e-8&&g.blendWeights.every(x=>x>0));
     gates.push(g.blendWeights);
   }
 });
 const gate=gates.length?[0,1,2].map(i=>{
    const v=gates.map(g=>g[i]);
    return [Math.min(...v),sum(v)/v.length,Math.max(...v)];
 }):null;
 return {...stats,actions,gate};
}
const share=t=>t[1]/Math.max(1e-9,t[0]+t[1]);
function grade(rows){
 const ok=rows.filter(r=>r.passed);
 const score=sum(ok.map(r=>18*(r.active===4)+6*r.active-.13*r.upwardNs-230*r.rmse-.15*r.peak
       -38*share(r.traction)-.11*r.traction[4]-.05*r.traction[1]));
 return {passed:ok.length,allActive:ok.filter(r=>r.active===4).length,
   rearShare:sum(ok.map(r=>share(r.traction)))/ok.length,score,
   rmse:sum(ok.map(r=>r.rmse))/ok.length,edge:sum(ok.map(r=>r.upwardNs))/ok.length};
}
const compact=r=>[r.passed,r.active,r.rmse,r.upwardNs,r.peak,r.actions,r.traction.map(round)];
if(stage==='rank'){
 const {run}=await stairRunner(site,'rank',base);
 const heads=read('heads');
 const reports=[];
 for(const [i,candidate] of candidates.entries())if(i%3===Number(part)){
   const rows=valid.map(c=>assess(run,c,{blend:{...heads,...candidate}}));
   const stats=grade(rows);
   console.log(i,candidate,stats,new Date());
   reports.push({i,...candidate,stats,rows:rows.map(compact)});
   write('rank'+part,reports);
 }
}
if(stage==='freeze'){
 const results=[0,1,2].flatMap(k=>read('rank'+k)).sort((a,b)=>b.stats.passed-a.stats.passed||b.stats.score-a.stats.score);
 assert.equal(new Set(results.map(c=>c.i)).size,candidates.length);
 const {strength,margin,force,stats}=results[0];
 console.log('Selected',strength,margin,force,stats);
 write('policy',{blend:{...read('heads'),strength,margin,force}});
 write('selection',{valid,results});
}

// Independently replay pre-registered controls from rest after locking weights.
const tests=[...fresh,...old,...hard.filter(c=>!old.includes(c))];
const modes=['horizon','blend'];
const allModes=['horizon','fixed','motion','neutral','blend'];
const controls=policy=>({
 fixed:{blend:{...policy.blend,strength:0}},
 motion:{blend:{...policy.blend,force:0}},
 neutral:{blend:{...policy.blend,margin:1}}
});
if(stage==='pair'){
 const {run,params,Navigator}=await stairRunner(site,'pair',base);
 const policy=read('policy');
 assert.deepEqual(params.gripBlend,policy);
 for(const [key,name] of [['blendEnabled','Blend'],['horizonEnabled','Horizon'],['conditionalEnabled','Conditional']])
   assert.equal(new Navigator({...params,[key]:true}).grip.constructor.name,name);
 const records=[];
 for(const [i,c] of tests.entries())if(i%3===Number(part)){
   const horizon=assess(run,c,undefined),blend=assess(run,c,policy);
   const variants=i<fresh.length?Object.fromEntries(Object.entries(controls(policy)).map(([name,p])=>
     [name,assess(run,c,p)])):{};
   records.push({i,...settings(c),horizon,blend,...variants});
   if(records.length%8===0)console.log(i,records.length,new Date());
 }
 write('pair'+part,records);
}

function summarize(rows,names=modes){
 const summary=compare(rows,names);
 const common=rows.filter(r=>names.every(k=>r[k].passed));
 for(const name of names){
   const g=summary[name];
   g.choices=[0,1,2].map(j=>sum(rows.map(r=>r[name].actions[j])));
   const trials=rows.map(r=>r[name]).filter(r=>r.gate);
   if(trials.length){
     g.weights=[0,1,2].map(j=>[Math.min(...trials.map(r=>r.gate[j][0])),
         sum(trials.map(r=>sum(r.actions)*r.gate[j][1]))/sum(g.choices),
         Math.max(...trials.map(r=>r.gate[j][2]))]);
   }
   if(common.length){
     const impulses=common.map(r=>r[name].traction);
     g.tractionMean=impulses[0].map((_,j)=>sum(impulses.map(t=>t[j]))/impulses.length);
     g.rearShare=sum(impulses.map(share))/impulses.length;
   }
 }
 return summary;
}
// Preserve shared random ramps when bootstrapping matched traction measurements.
function forceInterval(rows){
 seed=7741984;
 const values=[];
 for(let i=0;i<5000;i++){
   let count=0,delta=0;
   for(let j=0;j<rows.length/4;j++){
     const index=4*Math.floor(u()*rows.length/4);
     for(const {horizon,blend} of rows.slice(index,index+4)){
       if(horizon.passed&&blend.passed){
         delta+=share(blend.traction)-share(horizon.traction);
         count++;
       }
     }
   }
   if(count)values.push(100*delta/count);
 }
 values.sort((a,b)=>a-b);
 return [.025,.975].map(q=>round(values[Math.floor(q*values.length)]));
}
function report(rows){
 const independent=rows.slice(0,128);
 const history=rows.slice(128,256);
 return {
   history:summarize(history),hard:summarize(rows.slice(128).filter(r=>!r.horizon.passed)),
   fresh:summarize(independent),ci:{...intervals(independent,...modes),rearSharePP:forceInterval(independent)},
   ablation:summarize(independent,allModes),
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
   if(c.horizon){
     const {gate,traction,...actual}=rows[i].horizon;
     assert.deepEqual(actual,c.horizon);
   }
   if(i<fresh.length){
     assert.equal(rows[i].neutral.actions[1]+rows[i].neutral.actions[2],0);
     assert.ok(rows[i].fixed.gate.every(([min,_,max])=>min===max));
   }
   for(const k of i<fresh.length?allModes:modes){
     const f=rows[i][k].traction;
     assert.ok(f.length===7&&f.every(v=>Number.isFinite(v)&&v>=0));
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
     console.log(k,a.n,a.passed,a.allActive,a.matched.n,a.matched.rmse,a.matched.upwardNs,a.choices,
         round(a.rearShare??0),a.tractionMean?.slice(0,2).map(round));
   }
 }
 console.log('AB fixes',result.history.fixed,'lost',result.history.lost,'CI',result.ci);
}
if(stage==='smoke'){
 const {run,params,Navigator}=await stairRunner(site,'smoke',base);
 const policy=read('policy');
 assert.deepEqual(params.gripBlend,policy);
 const selected=read('selection');
 assert.deepEqual(selected.valid,valid);
 const winner=selected.results[0];
 for(const k of ['strength','margin','force'])assert.deepEqual(winner[k],policy.blend[k]);
 assert.ok(winner.strength>0&&winner.force>0&&winner.force<1);
 const archive=read('paired');
 check(archive.rows);
 assert.deepEqual(archive,report(archive.rows));
 const training=read('training');
 assert.equal(training.trajectories,train.length);
 assert.equal(training.branches,3*training.decisions);
 assert.deepEqual(training.trials.map(t=>t.c),JSON.parse(JSON.stringify(train.map(settings))));
 const original=await stairRunner(site,'pair',{effect:true,conditional:true,horizon:true,traction:true,fork:probe});
 for(const preset of training.presets){
   const index=preset.index;
   const trace=sample(original.run,original.params,index);
   assert.deepEqual(JSON.parse(JSON.stringify(trace)),preset);
   assert.deepEqual(trace.samples.map(s=>s.ticks),training.trials[index].rows.map(r=>r.ticks));
   for(const [j,s] of trace.samples.entries()){
     const t=training.trials[index].rows[j];
     assert.equal(s.policy,t.policy);
     assert.deepEqual(s.arms.map(r=>r.full.passed),t.passed);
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
   for(const [name,p] of Object.entries({horizon:undefined,blend:policy,...controls(policy)}))
     assert.deepEqual(assess(run,c,p),c[name]);
   assert.deepEqual(compact(assess(run,valid[i],policy)),winner.rows[i]);
 }
 const construct=changes=>new Navigator({...params,blendEnabled:true,
       gripBlend:{blend:{...policy.blend,...changes}}}).grip;
 for(const changes of [{heads:[[0]]},{margin:NaN},{force:-1},{gate:{...policy.blend.gate,matrix:[]}}])
   assert.throws(()=>construct(changes),/Invalid adaptive traction/);
 const actor=construct({}),x=Array(22).fill(0);
 actor.select(x);
 const w=actor.blendWeights;
 x[2]=x[3]=x[11]=1;
 actor.select(x);
 assert.notDeepEqual(w,actor.blendWeights);
 assert.ok(Math.abs(sum(actor.blendWeights)-1)<1e-9);
 actor.reset();
 assert.equal(actor.blendWeights,null);
 for(const a of [1,2]){
   const heads=Array.from({length:12},(_,j)=>[j<6?0:j%2===a-1?1:-1]);
   const force=construct({heads,force:1,margin:.05});
   assert.equal(force.select(x)%3,a);
   assert.equal(construct({heads,force:0,margin:.05}).select(x)%3,0);
 }
 const {tangent}=await import('./stair_observer.js');
 const frame=[0,0,1,1,0,0,0,1,0];
 assert.equal(tangent([100,0,0],frame,1,0,true),0);
 assert.equal(tangent([100,8,4],frame,1,0,false),-8);
 assert.equal(tangent([100,8,4],frame,0,1,true),4);
 assert.equal(tangent([100,0,0],[1,0,0,0,0,1,0,1,0],1,0,true),0);
 // Independently check sign, magnitude and yaw projection on a flat
 // approach. Generalized constraint reactions include small non-contact
 // terms, so this is a tolerance test, not equality on rough terrain.
 const {axleTraction}=await import(resolve(site,'stair_observer.js'));
 const {loadMuJoCo,Physics,makeXML}=await import(resolve(site,'drive_wasm.js'));
 const robot=readFileSync('.d1-mjcf/robot.xml','utf8');
 const M=await loadMuJoCo('./mujoco');
 const sim=new Physics(M,makeXML(robot,params.courses.find(c=>c.id==='stairs_80')));
 try{
   assert.deepEqual(sim.wheels.map(i=>sim.geometry[i].name.slice(0,2)),['FL','FR','RL','RR']);
   for(const direction of [-1,1]){
     sim.reset(0,0,direction*.76);
     for(let i=0;i<12;i++)sim.step();
     let net=0,measured=0;
     sim.stairs={tick(){},sample(){
       const [f,b]=axleTraction(sim),yaw=sim.yaw,q=sim.d.qfrc_constraint;
       net+=.002*(Math.cos(yaw)*q[0]+Math.sin(yaw)*q[1]);
       measured+=.002*(f+b);
     }};
     for(let i=0;i<8;i++)sim.step({base:direction*.32});
     delete sim.stairs;
     assert.ok(direction*measured>5&&Math.abs(net-measured)<.08);
   }
 }finally{sim.dispose()}
 console.log('PASS',tests.length,'paired cases, adaptive gate, traction audit and control routing');
}
