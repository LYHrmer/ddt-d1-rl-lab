// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';
import {Wide} from './grip_online.js';

const [dir,mode='pair',out='d1_mac/results/grip_wide_web']=process.argv.slice(2);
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
  const deployed=['pair','smoke','confirm','ablate'].includes(mode);
  const nav=new Navigator({...params,gripJoint:undefined,gripWide:deployed?weights:undefined});
  if(weights&&!deployed)
    nav.grip=new Wide({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,timing:[0,0,0,0],...weights});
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
    let gain=0,sumCmd=0,countCmd=0;
    const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
    while(ticks<(deployed?2250:650)){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      const x0=sim.d.qpos[0];
      const command=speed+(end-speed)*Math.min(1,Math.max(0,(ticks*.02-start)/duration));
      if(entry!=null&&finish==null){sumCmd+=command;countCmd++}
      nav.step(sim,{speed:command});
      gain=Math.max(gain,nav.grip.gain||0);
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
    return {shift:nav.grip.shift||0,gain:round(gain),air:events.map(row=>[row[0].maxAir,row[2].maxAir]),edgeNs:events.map(row=>[round(row[0].upward),round(row[2].upward)]),passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
      actual:passed?round(actual):null,upwardNs:round(impulse),adjust:nav.grip.active};
  }finally{sim.dispose();force.delete()}
}



const archive=JSON.parse(readFileSync(new URL('./results/grip_adaptive_web/paired.json',import.meta.url)));
const changes=archive.changes.rows;
const constant=[...archive.surface.rows,...archive.shifted.rows,...archive.holdout.rows,...archive.fresh.rows];
const hard=changes.find(r=>!r.adaptive.passed);
const anchor=archive.surface.rows[0];
const seed=Number(process.argv[5]);
let rng=seed;
const u=()=>((rng=(Math.imul(1664525,rng)+1013904223)>>>0)+.5)/4294967296;
const normal=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const read=path=>JSON.parse(readFileSync(resolve(out,path+'.json')));
const avg=a=>a.length?sum(a)/a.length:null;
const dims=[.025,.06,.8,.022,.06,.8,.03,.065,1.2,.034,.055,1.2];
const score=r=>!r.passed?-150:r.active*5.-.060*r.upwardNs-.28*r.peak-7*(!r.speedOK);
function jitter(){
 const x=u();
 const speed=.55+.08*u(),end=.45+.07*u();
 return {speed,end,mu:x<.5?.36+.05*u():x<.7?'smooth':x<.9?'patch':null,
    start:2.65+.95*u(),duration:.80+.98*u()};
}
if(mode==='train'){
 const rows=[];
 let mean=dims.map(()=>0),sd=dims.slice();
 for(let epoch=0;epoch<11;epoch++){
  const batch=[];
  const cases=[hard,[changes[0],changes[2],changes[8],changes[9],changes[3],changes[10],changes[11]][epoch%7],jitter()];
  for(let i=0;i<13;i++){
    const transfer=mean.map((v,j)=>Math.min(dims[j]*2.5,Math.max(-dims[j]*2.5,v+normal()*sd[j])));
    const stats=[];
    for(const c of cases){
      const r=run(c,{transfer});
      stats.push([score(r),r.active,r.upwardNs,r.peak,r.actual]);
      if(!r.passed||stats.length===1&&(r.active<3||!r.speedOK||r.peak>22||r.upwardNs>196))break;
    }
    const scores=stats.map(s=>s[0]);
    const fitness=avg(scores)+.3*Math.min(...scores)+(scores.length===3?0:-31)+.25*scores[0];
    batch.push({transfer,fitness,stats});
  }
  batch.sort((a,b)=>b.fitness-a.fitness);
  const elite=batch.slice(0,4);
  mean=mean.map((v,j)=>.25*v+.75*avg(elite.map(e=>e.transfer[j])));
  sd=sd.map((v,j)=>Math.max(.18*dims[j],.35*v+.65*Math.sqrt(avg(elite.map(e=>(e.transfer[j]-mean[j])**2)))));
  rows.push(...batch);
  console.log(seed,epoch,batch[0].fitness.toFixed(2),JSON.stringify(batch[0].stats));
  write('train'+seed+'.json',{seed,rows});
 }
}

const descents=changes.filter(c=>c.speed>c.end);
function forward(c,m){
 const r=run(c,m);
 return [r.passed?r.active:-1,r.upwardNs,r.peak,r.actual,r.speedOK,score(r)];
}
function measure(stats){
 const pass=stats.filter(s=>s[0]>=0);
 return {n:stats.length,passed:pass.length,active:sum(pass.map(s=>s[0])),impulse:round(avg(pass.map(s=>s[1]))),
   worst:Math.max(...pass.map(s=>s[2])),speedOK:pass.filter(s=>s[4]).length,
   fitness:round(avg(stats.map(s=>s[5]))+.15*Math.min(...stats.map(s=>s[5])))};
}
if(mode==='select'){
 const rows=read('train'+seed).rows;
 const picks=rows.map((r,i)=>({...r,i})).filter(r=>r.stats[0][0]>0&&r.stats[0][2]<185).sort((a,b)=>b.fitness-a.fitness).slice(0,18);
 const results=[];
 for(const {i,transfer} of picks){
   const stats=[];
   for(const c of descents){
     const s=forward(c,{transfer});stats.push(s);
     if(s[0]<0||s[2]>25||!s[4]||s[1]>315)break;
   }
   const summary=measure(stats);
   results.push({seed,i,transfer,stats,...summary});
   console.log(seed,i,JSON.stringify(summary));
   write('select'+seed+'.json',{results});
 }
}

const shapeIndices=[64,65,119,127,143,147,156,45,9,36,61,10,28,47,87];
if(mode==='shape'){
 const results=[];
 for(let k=0;k<80;k++){
   const timing=Array.from({length:4},()=>.004+.016*(u()-u()));
   const m={transfer:dims.map(()=>0),timing};
   const stats=[];
   for(const i of shapeIndices){
     const s=forward(constant[i],m);stats.push(s);
     if(s[0]<(stats.length===1?3:stats.length<5?2:1)||s[2]>23||s[1]>245||!s[4])break;
   }
   const summary=measure(stats);
   results.push({seed,k,timing,stats,...summary});
   if(k%4===0||stats.length>=8)console.log(seed,k,JSON.stringify(summary));
   write('shape'+seed+'.json',{results});
 }
}
const zero={timing:[0,0,0,0],transfer:dims.map(()=>0)};
if(mode==='audit'){
 const rows=[];
 for(const [i,c] of [...changes,...constant].entries()){
   const r=run(c,zero);
   rows.push({i:i-changes.length,shift:r.shift,braking:r.gain});
   assert.equal(r.state,c.adaptive.state);
   assert.equal(r.upwardNs,c.adaptive.upwardNs);
   if(r.shift>0||r.gain>0)console.log(i-changes.length,round(r.shift),round(r.gain),c.speed,c.mu);
   write('affected.json',{rows});
 }
}

const shapeSet=[31,32,33];
const chooseShape=()=>{
 const indices=read('affected').rows;
 assert.equal(indices.length,changes.length+constant.length);
 const affected=indices.filter(r=>r.i>=0&&r.shift&&!shapeIndices.includes(r.i)).map(r=>r.i);
 const key=i=>(constant[i].load?.passed?0:-1)+constant[i].speed;
 affected.sort((a,b)=>key(a)-key(b));
 const shortlist=shapeSet.flatMap(s=>read('shape'+s).results.filter(r=>r.speedOK===shapeIndices.length)
   .sort((a,b)=>b.active-a.active-.20*(b.impulse-a.impulse)).slice(0,4));
 return {affected,shortlist};
};
if(mode==='sweep'){
 const {affected,shortlist}=chooseShape();
 const results=[];
 for(const m of shortlist.filter(m=>m.seed===seed)){
   const stats=[];
   for(const i of affected){
     const c=constant[i];
     const s=forward(c,{...zero,timing:m.timing});
     stats.push(s);
     if(s[0]<0||s[2]>26||!s[4]&&c.adaptive.speedOK)break;
   }
   const final=measure([...m.stats,...stats]);
   results.push({seed,k:m.k,timing:m.timing,stats,...final});
   console.log(seed,m.k,affected.length,JSON.stringify(final));
   write('sweep'+seed+'.json',{results,affected});
 }
}
const transfers=()=>{
 const best=[1,2].flatMap(s=>read('select'+s).results)
  .filter(r=>r.speedOK===8).sort((a,b)=>b.fitness-a.fitness);
 const bestHard=best.filter(r=>r.stats[1][0]===4);
 return [...new Set([...best.slice(0,4),...bestHard.slice(0,2)])];
};
const jointCases=()=>[hard,...changes.filter(r=>r!==hard)];
if(mode==='joint'){
 const {affected}=chooseShape();
 const target=shapeIndices.length+affected.length;
 const results=[];
 const keep=transfers();
 const shapes=read('sweep'+seed).results.filter(t=>t.passed===target);
 for(const shape of shapes){
   for(const t of keep){
     const stats=[];
     for(const c of jointCases()){
       const r=forward(c,{transfer:t.transfer,timing:shape.timing});
       stats.push(r);
       if(r[0]<1||r[2]>25||!r[4]||stats.length===1&&(r[0]<3||r[1]>205))break;
     }
     const final=measure(stats);
     results.push({seed,k:shape.k,t:t.seed,i:t.i,stats,...final});
     console.log(seed,shape.k,t.seed,t.i,JSON.stringify(final));
     if(final.speedOK===changes.length&&final.active>=54&&final.impulse<=155)break;
   }
 }
 write('joint'+seed+'.json',{results});
}
const release=()=>JSON.parse(readFileSync(new URL('./results/grip_wide_web/policy.json',import.meta.url)));
const scenarios=()=>{
 const data={};
 for(const k of ['changes','surface','terrain','shifted','holdout','fresh'])
   data[k]=archive[k].rows.map(({load,adaptive,risk,online,...setting})=>setting);
 // Generate only after development. Share the same command and road knobs
 // over four surfaces, including both low and changing friction.
 rng=819245;
 data.constant=[];data.braking=[];data.broad=[];
 for(let i=0;i<12;i++){
   const low=.36+.06*u(),high=.67+.17*u(),offset=-.18+.36*u();
   const v=.45+.15*u(),s=.55+.08*u(),end=.45+.08*u();
   const start=2.65+.95*u(),duration=.8+.98*u(),b=.45+.35*u();
   for(const mu of [null,low,'smooth','patch']){
     const env={mu,low,high,offset};
     data.constant.push({...env,speed:v});
     data.braking.push({...env,speed:s,end,start,duration});
     data.broad.push({...env,speed:b});
   }
 }
 return data;
};
const summary=(rows,key)=>{
 const pass=rows.filter(r=>r[key].passed).map(r=>r[key]);
 return {n:rows.length,passed:pass.length,active:sum(pass.map(r=>r.active)),
   allActive:pass.filter(r=>r.active===4).length,speedOK:pass.filter(r=>r.speedOK).length,
   avgNs:round(avg(pass.map(r=>r.upwardNs))),meanPeak:round(avg(pass.map(r=>r.peak))),
   activeNs:round(sum(pass.map(r=>r.activeNs))/sum(pass.map(r=>r.active)))};
};
const report=rows=>{
 const common=rows.filter(r=>r.wide.passed&&r.adaptive.passed);
 return {adaptive:summary(rows,'adaptive'),wide:summary(rows,'wide'),
   fixed:rows.filter(r=>r.wide.passed&&!r.adaptive.passed).length,
   lost:rows.filter(r=>!r.wide.passed&&r.adaptive.passed).length,
   paired:{adaptive:summary(common,'adaptive'),wide:summary(common,'wide')}};
};
if(mode==='pair'||mode==='smoke'){
 assert.deepEqual(params.gripWide,release());
 const todo=mode==='smoke'?{changes:scenarios().changes,surface:[anchor]}:scenarios();
 const [part,total]=(process.argv[5]??'0/1').split('/').map(Number);
 let ordinal=0;
 const results=[];
 for(const [group,items] of Object.entries(todo)){
   for(const [i,c] of items.entries()){
     if(ordinal++%total!==part)continue;
     const adaptive=run(c,undefined),wide=run(c,params.gripWide);
     const prior=archive[group]?.rows[i]?.adaptive;
     if(prior)for(const k of Object.keys(prior))assert.equal(adaptive[k],prior[k],group+' '+i+' '+k);
     if(mode==='smoke'){
       const saved=read('paired')[group].rows[i];
       assert.deepEqual(wide,saved.wide);
       assert.ok(wide.passed);
     }
     results.push({group,i,row:{...c,adaptive,wide}});
     console.log(group,i,adaptive.state,wide.state,adaptive.active,wide.active);
   }
 }
 if(mode==='pair')write('pair'+part+'.json',{results});
}
if(mode==='merge'){
 const parts=Array.from({length:seed},(_,i)=>read('pair'+i).results).flat();
 const result={};
 for(const [group,items] of Object.entries(scenarios())){
   const rows=items.map((c,i)=>{
     const matches=parts.filter(x=>x.group===group&&x.i===i);
     assert.equal(matches.length,1);
     const {adaptive,wide,...setting}=matches[0].row;
     assert.deepEqual(setting,c);
     return matches[0].row;
   });
   result[group]={rows,stats:report(rows)};
   console.log(group,JSON.stringify(result[group].stats));
 }
 assert.equal(result.changes.stats.wide.passed,16);
 assert.equal(result.surface.rows[0].wide.active,4);
 for(const g of ['surface','terrain','shifted','holdout','fresh'])assert.equal(result[g].stats.lost,0);
 write('paired.json',result);
}
if(mode==='release'){
  const populations=[1,2].map(s=>{
    const rows=read('train'+s).rows;
    assert.equal(rows.length,143);
    const epochs=Array.from({length:11},(_,epoch)=>{
      const batch=rows.slice(epoch*13,epoch*13+13);
      return {epoch,rollouts:sum(batch.map(r=>r.stats.length)),best:round(batch[0].fitness),
        hard:batch[0].stats[0]};
    });
    return {seed:s,epochs,rollouts:sum(epochs.map(e=>e.rollouts)),count:rows.length};
  });
  const brief=({timing,transfer,stats,...s})=>({...s,rollouts:stats.length});
  const screening=[1,2].flatMap(s=>read('select'+s).results.map(brief));
  const retiming=shapeSet.map(s=>{
    const list=read('shape'+s).results;
    assert.equal(list.length,80);
    return {seed:s,count:list.length,rollouts:sum(list.map(r=>r.n)),eligible:list.filter(r=>r.speedOK===15).length};
  });
  const {affected}=chooseShape();
  const sweep=shapeSet.flatMap(s=>read('sweep'+s).results.map(brief));
  const combinations=shapeSet.flatMap(s=>read('joint'+s).results);
  const accepted=combinations.find(r=>r.speedOK===16&&r.active>=54&&r.impulse<=155);
  assert.ok(accepted);
  const {seed:s,k,t,i}=accepted;
  const timing=read('shape'+s).results[k].timing;
  const transfer=read('train'+t).rows[i].transfer;
  const joint=combinations.map(brief);
  const counts=[populations,screening,retiming,sweep,joint].map(g=>sum(g.map(r=>r.rollouts)));
  const report={baseline:'09c27a4',rollouts:sum(counts),byStage:counts,
    audited:read('affected').rows.length,shapeIndices,affected,populations,screening,retiming,sweep,
    joint,winner:accepted};
  write('policy.json',{transfer,timing});
  write('training.json',report);
  console.log(report.rollouts,counts,s,k,t,i);
}
const extra=()=>{
  rng=720547;
  const cases=[];
  for(let i=0;i<24;i++){
    const low=.36+.06*u(),high=.67+.17*u(),offset=-.18+.36*u();
    const speed=.55+.08*u(),end=.45+.08*u();
    const start=2.65+.95*u(),duration=.8+.98*u();
    for(const mu of [null,low,'smooth','patch'])cases.push({speed,end,start,duration,low,high,offset,mu});
  }
  return cases;
};
if(mode==='confirm'){
  assert.deepEqual(params.gripWide,release());
  const [part,total]=(process.argv[5]??'0/1').split('/').map(Number);
  const rows=[];
  for(const [i,c] of extra().entries()){
    if(i%total!==part)continue;
    const adaptive=run(c,undefined),wide=run(c,params.gripWide);
    rows.push({...c,adaptive,wide});
    console.log(i,adaptive.state,wide.state);
  }
  write('confirm'+part+'.json',{rows});
}
if(mode==='pool'){
  const parts=Array.from({length:seed},(_,i)=>read('confirm'+i).rows);
  const rows=extra().map((c,i)=>{
    const r=parts[i%seed][Math.floor(i/seed)];
    const {adaptive,wide,...setting}=r;
    assert.deepEqual(c,setting);
    return r;
  });
  const initial=read('paired').braking.rows;
  write('confirmation.json',{seed:720547,stats:report(rows),pooled:report([...initial,...rows]),rows});
  console.log(report(rows));
}
if(mode==='ablate'){
  assert.deepEqual(params.gripWide,release());
  const parts=read('paired');
  const [part,total]=(process.argv[5]??'0/1').split('/').map(Number);
  const rows=[];
  const m=release();
  const tests=[...parts.changes.rows,...parts.braking.rows];
  for(const [i,c] of tests.entries()){
    if(i%total!==part)continue;
    const noTransfer=run(c,{...m,transfer:zero.transfer});
    const noTiming=run(c,{...m,timing:zero.timing});
    rows.push({i,noTransfer,noTiming});
    console.log(i,c.adaptive.state,noTransfer.state,noTiming.state,c.wide.state);
  }
  write('ablate'+part+'.json',{rows});
}
if(mode==='combine'){
  const items=Array.from({length:seed},(_,i)=>read('ablate'+i).rows).flat().sort((a,b)=>a.i-b.i);
  const src=read('paired');
  const result={};
  for(const g of ['changes','braking']){
    const comparisons=src[g].rows.map((sample,index)=>{
      const i=g==='changes'?index:index+changes.length;
      const {noTiming,noTransfer}=items[i];
      assert.equal(items[i].i,i);
      return {...sample,noTiming,noTransfer};
    });
    const methods=['adaptive','noTransfer','noTiming','wide'];
    const common=comparisons.filter(r=>methods.every(k=>r[k].passed));
    const summarize=rows=>Object.fromEntries(methods.map(k=>[k,summary(rows,k)]));
    result[g]={summary:summarize(comparisons),paired:summarize(common)};
  }
  write('ablation.json',{...result,items});
}
