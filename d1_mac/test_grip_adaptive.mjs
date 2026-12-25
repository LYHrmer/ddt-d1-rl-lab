// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Adaptive} from './grip_online.js';

const [dir,mode='pair',out='d1_mac/results/grip_adaptive_web']=process.argv.slice(2);
const local=file=>import(pathToFileURL(resolve(dir,file)).href);
const {Navigator}=await local('drive_adapter.js');
const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
const {applyRoad}=await local('grip_online.js');
const M=await loadMuJoCo('./mujoco');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const round=v=>Math.round(v*10000)/10000;
const sum=a=>a.reduce((x,y)=>x+y,0);
const write=(file,data)=>writeFileSync(resolve(out,file),JSON.stringify(data,null,2)+'\n');

function run({speed,end=speed,mu=null,low=.38,high=.72,offset=0,route='stairs_80'},weights,collect){
  const course=params.courses.find(c=>c.id===route);
  const edges=course.profile.flatMap(([x,top],i,a)=>{
    const prev=a[i-1];
    return prev&&prev[0]===x&&top>prev[1]?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
  });
  assert.equal(edges.length,4);
  const enter=edges[0].x-.5,exit=edges.at(-1).x+.60;
  const wrapped=Object.create(M),force=new M.DoubleBuffer(6);
  const sim=new Physics(wrapped,makeXML(xml,course));
  const projected={...params,gripJoint:undefined,gripWide:undefined,gripAdaptive:weights,gripLoad:weights===null?undefined:params.gripLoad};
  const nav=new Navigator(projected);
  if(['train','select','recover','verify','filter','ablate'].includes(mode)){
    nav.grip=new Adaptive({...params.gripOnline,...params.gripLoad,...weights});
    if(mode==='ablate'&&weights.noRisk)nav.grip.liveWeight=()=>0;
  }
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
    let sumCmd=0,countCmd=0;
    const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
    while(ticks<(['pair','ablate','smoke'].includes(mode)?2250:650)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      const x0=sim.d.qpos[0];
      const command=speed+(end-speed)*Math.min(1,Math.max(0,(ticks*.02-3.)/1.3));
      if(entry!=null&&finish==null){sumCmd+=command;countCmd++}
      nav.step(sim,{speed:command});
      const x=sim.d.qpos[0];
      ticks++;
      if(entry===null&&x>=enter)entry=at(enter,x,x0);
      if(finish===null&&x>=exit)finish=at(exit,x,x0);
      peak=Math.max(peak,Math.abs(sim.pitch*180/Math.PI));
      if(collect&&entry&&!finish)collect(sim,nav);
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
    return {passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}


const archive=JSON.parse(readFileSync(new URL('./results/grip_web/paired.json',import.meta.url)));
const full=[...archive.shifted.rows,...archive.holdout.rows];
const missed=full.filter(c=>!c.current.passed);
const anchor=archive.surface.rows[0];
const reference=params.gripLoad;
const dims=[.014,.033,.6,.021,.057,1,.021,.045,.9,.026,.048,.036,.9,.8,.005,.008,.004,.009];
const avg=a=>a.length?sum(a)/a.length:NaN;
const seed=Number(process.argv[5]);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
function decode(x){
 const loadControl=reference.loadControl.slice();
 for(let i=10;i<14;i++)loadControl[i]+=x[4+i];
 return {adapt:x.slice(0,14),loadControl};
}
const score=(c,s)=>s.passed?Math.min(s.active,3)*1.2+s.active*1.7-.056*s.upwardNs-.34*s.peak-20*Math.abs(1-s.actual/c.speed)-4*(!s.speedOK):-50;
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const checks=[...missed,...archive.surface.rows.filter(r=>r.speed<.6&&r!==anchor),
  archive.terrain.rows.find(r=>r.speed===.45&&r.route==='stairs_80'),...full.filter(r=>r.current.passed)];
if(mode==='train'){
const rows=[];
let mean=dims.map(()=>0),sd=dims.slice();
mean[4]=-.05;mean[15]=-.003;mean[17]=-.012;
for(let epoch=0;epoch<15;epoch++){
 const batch=[];
 for(let i=0;i<14;i++){
   const x=mean.map((a,j)=>Math.max(-2.5*dims[j],Math.min(2.5*dims[j],a+sd[j]*normal())));
   const weights=decode(x);
   const cases=[anchor,missed[(2*epoch)%8],missed[(2*epoch+3)%8],{speed:.45+.145*u(),mu:[.37,'patch','smooth',null][epoch%4]}];
   const scores=[],summary=[];
   for (const c of cases){
     const r=run(c,weights);
     scores.push(score(c,r));summary.push([r.passed?r.active:-1,r.upwardNs,r.peak,r.actual]);
     if(!r.passed||scores.length===1&&(r.active<3||r.peak>20||r.upwardNs>205))break;
   }
   const s=summary[0];
   const fitness=(scores.length===4?0:-38)+avg(scores)+.42*Math.min(...scores)+.35*scores[0]+(s[0]===4?4:0);
   batch.push({fitness,summary,x,cases:cases.map(({speed,mu})=>({speed,mu}))});
 }
 batch.sort((a,b)=>b.fitness-a.fitness);
 rows.push(...batch);
 const elite=batch.slice(0,5);
 mean=mean.map((v,j)=>.23*v+.77*avg(elite.map(b=>b.x[j])));
 sd=sd.map((v,j)=>Math.max(.12*dims[j],.33*v+.67*Math.sqrt(avg(elite.map(b=>(b.x[j]-mean[j])**2)))));
 console.log(seed,epoch,round(batch[0].fitness),JSON.stringify(batch[0].summary));
 write('train'+seed+'.json',{seed,rows});
}
}
if(mode==='select'){
  const stages=read('train'+seed).rows;
  const picked=[];
  for (const [i,row] of stages.entries()){
    const [active,impulse,angle,velocity]=row.summary[0];
    if(active!==4||impulse>220||angle>19||Math.abs(velocity-.5)>.05)continue;
    const m=decode(row.x),stats=[];
    for(const c of checks){
      const r=run(c,m);
      stats.push([r.passed?r.active:-1,r.upwardNs,r.peak,r.actual]);
      const losses=stats.filter(s=>s[0]<0).length;
      if(losses>(stats.length<=8?1:stats.length<=20?2:4))break;
    }
    const successes=stats.filter(s=>s[0]>=0);
    const support=avg(successes.map(s=>s[1])),meanActive=avg(successes.map(s=>s[0]));
    const failures=stats.length-successes.length;
    const score=successes.length?stats.length-18*failures+meanActive*8-.15*support:null;
    console.log(seed,i,impulse,stats.length,failures,round(support),round(meanActive),round(score),stats.map(a=>a[0]<0?'_':a[0]).join(''));
    picked.push({seed,i,m,stats,score});
    write('picked'+seed+'.json',{picked});
  }
}
function report(rows){
  const keys=['online','load','adaptive'];
  const stats={};
  for(const k of keys){
    const entries=rows.map(r=>r[k]);
    const done=entries.filter(s=>s.passed);
    stats[k]={n:entries.length,passed:done.length,
       allActive:done.filter(s=>s.active===4).length,
       active:sum(done.map(s=>s.active)),speedOK:done.filter(s=>s.speedOK).length};
  }
  for(const other of ['online','load']){
    // Align endpoints: a short fall cannot be counted as a support saving.
    const pairs=rows.filter(r=>r[other].passed&&r.adaptive.passed);
    const match={n:pairs.length,fixed:0,lost:0};
    match.fixed=rows.filter(r=>!r[other].passed&&r.adaptive.passed).length;
    match.lost=rows.filter(r=>r[other].passed&&!r.adaptive.passed).length;
    if(match.n)for(const k of [other,'adaptive']){
      const sample=pairs.map(r=>r[k]);
      const active=sum(sample.map(r=>r.active));
      const upwardNs=round(sum(sample.map(r=>r.upwardNs)));
      match[k]={active,upwardNs,meanNs:round(upwardNs/match.n),
        activeMeanNs:active?round(sum(sample.map(r=>r.activeNs))/active):null,
        pitch:round(avg(sample.map(r=>r.peak)))};
    }
    stats['vs_'+other]=match;
  }
  return stats;
}
function tests(){
  let seed=880173;
  const random=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)+.5)/4294967296;
  const fresh=[];
  for(let i=0;i<12;i++){
    const speed=.45+.15*random();
    const low=.36+.04*random(),high=.65+.16*random(),offset=.2*(random()-.5);
    for(const mu of [null,low,'smooth','patch'])fresh.push({speed,mu,low,high,offset});
  }
  const changes=[];
  for(let i=0;i<4;i++){
    const a=.45+.045*random(),b=.555+.045*random();
    const [speed,end]=i%2?[a,b]:[b,a];
    for(const mu of [null,.38,'smooth','patch'])changes.push({speed,end,mu});
  }
  return {surface:archive.surface.rows,terrain:archive.terrain.rows,
    shifted:archive.shifted.rows,holdout:archive.holdout.rows,fresh,changes};
}
if(mode==='pair'){
  const groups=tests();
  const group=process.argv[5];
  const keys=['online','load','adaptive'];
  const [part,total]=(process.argv[6]??'0/1').split('/').map(Number);
  assert.ok(params.gripAdaptive);
  const rows=[];
  for(const c of groups[group].filter((c,i)=>i%total===part)){
    const {old,current,...setting}=c;
    const row={...setting};
    const risk=[];
    for(const k of keys){
      const w=k==='online'?null:k==='load'?undefined:params.gripAdaptive;
      const assess=(s,n)=>{
        const f=s.wheelFeedback().force,total=sum(f);
        if(total<30)return;
        const y=(f[0]+f[1])/total;
        risk.push([n.grip.uncertainty,Math.abs(y-n.grip.frontShare)]);
      };
      const r=row[k]=run(setting,w,k==='adaptive'?assess:null);
      const stored=k==='online'?old:k==='load'?current:null;
      if(stored)for(const metric of ['passed','actual','active','upwardNs','peak'])
        assert.equal(stored[metric],r[metric],JSON.stringify({group,setting,k,metric}));
    }
    row.risk=risk.reduce((bins,[u,v])=>{
      const b=bins[u<.20?0:1];
      b.n++;b.error+=v;b.risk+=u;return bins;
    },[{n:0,error:0,risk:0},{n:0,error:0,risk:0}]);
    rows.push(row);
    console.log(group,c.speed,c.mu,keys.map(k=>row[k].passed?row[k].active:-1).join(' '));
  }
  write(group+part+'.json',{rows,stats:report(rows)});
}
if(mode==='merge'){
  const total=Number(process.argv[5]);
  const data={};
  for(const [group,list] of Object.entries(tests())){
    const parts=Array.from({length:total},(_,i)=>read(group+i).rows);
    const rows=list.map((c,i)=>parts[i%total][Math.floor(i/total)]);
    const risk=[0,1].map(k=>{
      const n=sum(rows.map(r=>r.risk[k].n));
      return {observations:n,meanRisk:round(sum(rows.map(r=>r.risk[k].risk))/n),
        shareMAE:round(sum(rows.map(r=>r.risk[k].error))/n)};
    });
    data[group]={rows,stats:report(rows),risk};
    console.log(group,JSON.stringify(data[group].stats));
  }
  const combined=[...data.shifted.rows,...data.holdout.rows];
  data.extra=report(combined);
  data.missed=report(combined.filter(c=>!c.load.passed));
  write('paired.json',data);
}
// Development indices below refer to checks[] only. No index is exposed to Adaptive.
// Five slow starts that stalled in first-pass screening plus a patch recovery.
const hardIndices=[4,32,37,51,57,14];
if(mode==='recover'){
  const {m:base}=read('picked2').picked.find(p=>p.i===70);
  const list=hardIndices;
  const results=[];
  for(let iter=0;iter<60;iter++){
    const m={...base,stallSpeed:.118+.069*u(),stallControl:[.28*u(),.4*u(),-.25*u(),-.25+.4*u(),.65+.28*u()]};
    const stats=[];
    for(const i of list){
      const r=run(checks[i],m);
      stats.push([r.passed?r.active:-1,r.upwardNs,r.peak,r.actual]);
      if(!r.passed)break;
    }
    const n=stats.filter(s=>s[0]>=0).length;
    const score=n?avg(stats.slice(0,n).map((s,i)=>s[0]*3-.05*s[1]-.4*s[2]-20*Math.abs(s[3]/checks[list[i]].speed-1))):-100;
    console.log(seed,iter,n,round(score),m.stallSpeed,stats.map(s=>s[0]).join(','));
    results.push({iter,m,stats,n,score});
    write('recover'+seed+'.json',{results});
  }
}
if(mode==='verify'){
  const id=Number(process.argv[6]);
  const m=read('recover'+seed).results[id].m;
  const order=[58,19,21,43,44,9,10,13,15,17,...checks.map((_,i)=>i)];
  const stats=[];
  for(const i of new Set(order)){
    const r=run(checks[i],m);
    stats.push([i,r.passed?r.active:-1,r.upwardNs,r.peak,r.actual]);
    if(stats.filter(s=>s[1]<0).length>=2)break;
  }
  const success=stats.filter(s=>s[1]>=0);
  const score=success.length+8*avg(success.map(s=>s[1]))-.15*avg(success.map(s=>s[2]))-18*(stats.length-success.length);
  console.log(seed,id,success.length,stats.length,round(score),stats.filter(s=>s[1]<0).map(s=>s[0]).join(','));
  write('verify'+seed+'_'+id+'.json',{seed,id,m,score,stats});
}
// Early stopping on a separate subset of low-speed, near-stall development cases.
if(mode==='filter'){
  const candidates=[11,12,13].flatMap(s=>read('recover'+s).results.filter(r=>r.n===6).map(r=>({...r,seed:s})));
  const order=[55,58,19,21,43,44,9,10,13,15,17,22,27,30,31,33,35,38,46,52,53,59,64,65];
  const rows=[];
  for(const {seed,iter,m} of candidates){
    const test=[];
    for(const i of order){
      const r=run(checks[i],m);
      test.push([i,r.passed?r.active:-1,r.upwardNs,r.peak,r.actual]);
      if(!r.passed)break;
    }
    console.log(seed,iter,test.length,test.at(-1)[1]);
    rows.push({seed,iter,test});write('filter.json',{rows});
  }
}
if(mode==='ablate'){
  const [part,total]=process.argv[5].split('/').map(Number);
  const {adapt,loadControl}=params.gripAdaptive;
  const groups=tests(),rows=[];
  for(const g of ['shifted','holdout','fresh','changes']){
    for(const [i,c] of groups[g].entries())if(i%total===part){
      const priorPulse=run(c,{adapt,loadControl});
      const noRisk=run(c,{...params.gripAdaptive,noRisk:true});
      rows.push({g,i,priorPulse,noRisk});
    }
  }
  write('ablate'+part+'.json',{rows});
}
if(mode==='combine'){
  const data=read('paired'),result={};
  const rows=Array.from({length:seed},(_,i)=>read('ablate'+i).rows).flat();
  for(const [set,groups] of Object.entries({development:['shifted','holdout'],fresh:['fresh'],changes:['changes']})){
    const cases=rows.filter(r=>groups.includes(r.g)).map(({g,i,priorPulse,noRisk})=>{
      const {adaptive,speed,mu}=data[g].rows[i];
      return {g,i,speed,mu,priorPulse,noRisk,adaptive};
    });
    assert.equal(cases.length,sum(groups.map(g=>data[g].rows.length)));
    const s=report(cases.map(({priorPulse:online,noRisk:load,adaptive})=>({online,load,adaptive})));
    const rename=(row,k,label)=>{
      const {n,fixed,lost,adaptive}=row;
      return {n,fixed,lost,[label]:row[k],adaptive};
    };
    result[set]={stats:{priorPulse:s.online,noRisk:s.load,adaptive:s.adaptive,
      vs_priorPulse:rename(s.vs_online,'online','priorPulse'),vs_noRisk:rename(s.vs_load,'load','noRisk')},cases};
  }
  write('ablation.json',result);
}
if(mode==='release'){
  const scenario=c=>{
    const {speed,mu=null,route='stairs_80'}=c;
    return {speed,mu,route};
  };
  const brief=rows=>({candidates:rows.length,rollouts:sum(rows.map(r=>r.summary.length))});
  const populations=[1,2,3].map(seed=>{
    const {rows}=read('train'+seed);
    assert.equal(rows.length,210);
    const epochs=Array.from({length:15},(_,i)=>{
      const batch=rows.slice(i*14,i*14+14);
      return {epoch:i,...brief(batch),best:round(batch[0].fitness),anchor:batch[0].summary[0]};
    });
    const screening=read('picked'+seed).picked.map(({i,stats,score})=>{
      const passed=stats.filter(s=>s[0]>=0);
      return {id:i,anchor:rows[i].summary[0],rollouts:stats.length,passed:passed.length,
        score:score===null?null:round(score),failureIndices:stats.flatMap((s,j)=>s[0]<0?[j]:[])};
    });
    return {seed,...brief(rows),epochs,screening};
  });
  const shortlist=populations.flatMap(p=>p.screening.map(c=>({...c,seed:p.seed})));
  const start=shortlist.filter(r=>r.rollouts>=20).sort((a,b)=>a.anchor[1]-b.anchor[1])[0];
  assert.deepEqual([start.seed,start.id],[2,70]);
  const recovery=[11,12,13].map(seed=>{
    const {results}=read('recover'+seed);
    assert.equal(results.length,60);
    return {seed,candidates:results.length,rollouts:sum(results.map(r=>r.stats.length)),
      survivors:results.filter(r=>r.n===hardIndices.length).map(r=>({iter:r.iter,score:round(r.score)}))};
  });
  const filter=read('filter').rows.map(({seed,iter,test})=>({seed,iter,rollouts:test.length,
    passed:test.every(t=>t[1]>=0)}));
  const finalChecks=[[13,21],[11,52],[11,54]].map(([s,id])=>{
    const {seed,stats,score}=read('verify'+s+'_'+id);
    return {seed,id,rollouts:stats.length,passed:stats.filter(t=>t[1]>=0).length,score:round(score)};
  }).sort((a,b)=>b.score-a.score);
  const winner=finalChecks[0];
  assert.equal(winner.passed,checks.length);
  assert.ok(filter.some(c=>c.seed===winner.seed&&c.iter===winner.id&&c.passed));
  const {m}=read('verify'+winner.seed+'_'+winner.id);
  const totals=[populations,shortlist,recovery,filter,finalChecks].map(items=>sum(items.map(i=>i.rollouts)));
  const report={rollouts:sum(totals),byStage:totals,checks:checks.map(scenario),populations,start,
    hardIndices,recovery,filter,finalChecks,winner};
  write('training.json',report);
  write('policy.json',m);
  console.log(JSON.stringify({rollouts:report.rollouts,byStage:totals,start,winner}));
}
if(mode==='smoke'){
  const paired=read('paired');
  assert.deepEqual(params.gripAdaptive,read('policy'));
  const baseline=paired.surface.rows[0];
  const cases=[baseline,...paired.shifted.rows,...paired.holdout.rows].filter(c=>c===baseline||!c.load.passed);
  assert.equal(cases.length,9);
  for(const c of cases){
    const runNow=run(c,params.gripAdaptive);
    assert.deepEqual(runNow,c.adaptive);
    assert.ok(runNow.passed);
  }
  assert.equal(baseline.adaptive.active,4);
  assert.ok(baseline.adaptive.upwardNs<baseline.load.upwardNs);
  for(const group of ['surface','terrain','shifted','holdout','changes','fresh']){
    const {rows,stats}=paired[group];
    assert.deepEqual(report(rows),stats);
  }
  console.log('Adaptive baseline and eight former stalls match the report.');
}
