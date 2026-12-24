// Run the same 50 Hz Navigator + MuJoCo WASM as the public driver, without
// rendering. Layout geometry is given only to MuJoCo and the scoring code.
// node d1_mac/test_drive_fusion.mjs .mac-cache/site [d1_mac/results/fusion/assessment.json]
import assert from 'node:assert/strict';
import {audit} from './test_drive_contacts.mjs';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

// This script always reproduces the original fusion benchmark.
// The paired high-riser experiment lives in test_drive_recovery.mjs.
const dir=resolve(process.argv[2]||'.mac-cache/site');
const local=f=>import(pathToFileURL(resolve(dir,f)).href);
const {loadMuJoCo,makeXML,Physics}=await local('drive_wasm.js');
const {Navigator}=await local('drive_adapter.js');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json'),'utf8'));
const M=await loadMuJoCo('./mujoco');
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const course=params.courses.find(c=>c.id==='fusion');
const dt=.02;
// Ground speed over the same spatial windows as the native audit. Interpolate
// position crossings so that coarser sample times do not favour fast runs.
function meanSpeed(trace,from,to){
  function at(x){
    const i=trace.findIndex(p=>p.x>=x);
    if(i<1)return null;
    return dt*(i-(trace[i].x-x)/(trace[i].x-trace[i-1].x));
  }
  const a=at(from),b=at(to);
  return a===null||b===null?null:(to-from)/(b-a);
}
function run(spec,mode){
  const old=mode==='previous';
  const edges=spec.profile.flatMap(([x,top],i,profile)=>{
    const prev=profile[i-1];
    return prev&&prev[0]===x&&top-prev[1]>.03?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
  });
  assert.equal(edges.length,4);
  const wrapped=Object.create(M);
  const sim=new Physics(wrapped,makeXML(xml,spec),old?20:34,true);
  const force=new M.DoubleBuffer(6);
  const nav=new Navigator(params,old?true:'fusion',{recover:false});
  try{
    assert.equal(sim.rays.length,1080);
    if(mode==='blind')sim.depth=()=>[];
    const {events,track,setDelta}=audit(M,sim,edges,force);
    wrapped.mj_step=(m,d)=>{M.mj_step(m,d);track(m,d)};
    const step=sim.step.bind(sim);
    sim.step=action=>{
      const result=step(action);
      setDelta(action.delta??[0,0,0,0,0,0]);
      return result;
    };
    let s;
    for(let i=0;i<10;i++)s=nav.step(sim);
    let peak=0,roll=0,combined=0,firstSeen=null,terminal='timeout';
    const transitions=[],trace=[{x:s.x,y:s.y,yaw:s.yaw}];
    for(let t=1;t<=2250;t++){
      const prior=s;
      s=nav.step(sim,{speed:old ? .8 : 2.2});
      const stage=old?(nav.detected?'avoid':'cruise'):nav.stage;
      if(transitions.at(-1)?.stage!==stage)
        transitions.push({stage,t:(t-1)*dt,x:prior.x,vx:prior.vx});
      if(nav.detected&&firstSeen===null)firstSeen=prior.vx;
      peak=Math.max(peak,s.vx);
      roll=Math.max(roll,Math.abs(s.roll)*180/Math.PI);
      trace.push({x:s.x,y:s.y,yaw:s.yaw});
      if(t%10===0){
        const a=trace[t-10],dx=s.x-a.x,dy=s.y-a.y,d=s.yaw-a.yaw;
        const turn=Math.atan2(Math.sin(d),Math.cos(d));
        const c=Math.cos(a.yaw+.5*turn),u=Math.sin(a.yaw+.5*turn);
        if(c*dx+u*dy>.1*.2&&Math.abs(c*dy-u*dx)>.04*.2&&Math.abs(turn)>.08*.2)combined++;
      }
      if(sim.obstacleHit)terminal='collision';
      else if(Math.cos(s.pitch)*Math.cos(s.roll)<Math.cos(.9))terminal='fallen';
      else if(s.x< -2.4||Math.abs(s.y)>spec.width/2-.32)terminal='boundary';
      else if(s.x>=16.35)terminal='finish';
      if(terminal!=='timeout')break;
    }
    const crossed=events.filter(row=>row.every(e=>e.crossed)).length;
    const active=events.filter(row=>row.every(e=>e.active&&e.crossed)).length;
    const loaded=events.filter(row=>row.every(e=>e.loaded)).length;
    return {terminal,seconds:dt*(s.tick-10),x:s.x,y:s.y,yawDeg:s.yaw*180/Math.PI,
      crossed,active,loaded,cruiseMps:meanSpeed(trace,2,3),firstSeenMps:firstSeen,peakForwardMps:peak,
      peakRollDeg:roll,combinedMotionSeconds:combined*.2,
      boxMps:spec.boxes.map(({x})=>meanSpeed(trace,x-.25,x+.25)),transitions};
  }finally{sim.dispose();force.delete()}
}
function compare({seed=0,profile,boxes}){
  const spec={...course,profile,boxes};
  const learned=run(spec,'learned'),previous=run(spec,'previous');
  console.error(seed,...[learned,previous].map(r=>[r.terminal,r.x.toFixed(2),r.seconds.toFixed(2)].join(' ')));
  return {seed,learned,previous};
}
const demo=compare(course),blind=run(course,'blind');
const data=process.argv[3]?JSON.parse(readFileSync(process.argv[3],'utf8')):[];
const holdout=(data.holdout??data).map(row=>compare(row.learned??row));
function summary(arm){
  const rows=holdout.map(r=>r[arm]);
  const completed=rows.filter(r=>r.terminal==='finish'&&r.crossed===4);
  return {trials:rows.length,finished:completed.length,
    activePass:completed.filter(r=>r.active===4).length,
    collision:rows.filter(r=>r.terminal==='collision').length,
    timeout:rows.filter(r=>r.terminal==='timeout').length,
    meanTimeSeconds:completed.length?completed.reduce((s,r)=>s+r.seconds,0)/completed.length:null};
}
const stats={learned:summary('learned'),previous:summary('previous')};
console.log(JSON.stringify({summary:stats,demo,blind,holdout},(_,x)=>typeof x==='number'?+x.toFixed(5):x,2));
assert.equal(demo.learned.terminal,'finish');
assert.equal(demo.learned.crossed,4);
assert.equal(demo.learned.active,4);
assert.equal(demo.learned.loaded,4);
assert.ok(demo.learned.firstSeenMps>=2.0&&demo.learned.combinedMotionSeconds>0);
assert.ok(demo.learned.boxMps.every(v=>v>0&&v<demo.learned.firstSeenMps));
assert.ok(demo.learned.transitions.some(r=>r.stage==='terrain'));
assert.equal(blind.firstSeenMps,null);
assert.equal(blind.terminal,'collision');
