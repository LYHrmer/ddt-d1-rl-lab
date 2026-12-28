// node d1_mac/test_nav_motion.mjs SITE [--native] [--sense] [--case=cross] [--seeds=42,106]
// [--mode=motion|ppo|classic] [--dt=60] [--trace] [--strict]
// One JSON row per run. Units: metres, seconds, degrees, m/s and rad/s.
// Clearances are sampled at command times. Contacts come from MuJoCo substeps.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {PointNavigator} from './nav_control.js';
import {makePlanner,floorBounds} from './nav_planner.js';
import {odometry} from './nav_test_bridge.mjs';

// The Python session knows nothing about the target or local planner.
async function native(dt,sense){
  const bridge=`
import json,sys
from d1_mac.drive_server import Session,DT
for line in sys.stdin:
    packet=json.loads(line)
    if packet.get('reset'):
        options={'people_react':packet['peopleReact']} if 'peopleReact' in packet else {}
        if ${sense?'True':'False'}:
            options['stair_policy']='${process.env.D1_TEST_ARC==='1'?'arc':process.env.D1_TEST_ORBIT==='1'?'orbit':'sense'}'
        s=Session('nav_hub',challenge=packet['challenge'],motion_seed=packet['motionSeed'],**options)
    else:
        s.command(packet,s.p.tick*DT)
        for _ in range(packet['ticks']):
            s.step(s.p.tick*DT)
    r=s.snapshot()
    fields='x y t yaw pitch roll speed lateral_speed gyro_z status navDepth navDepthTime navDepthPose motionTime movers'
    if ${sense?'True':'False'}:
        r['senseCounts']=s.sense.counts if s.sense is not None else {}
        fields+=' senseCounts sensePose'
    if 'rearDepth' in r:
        fields+=' rearDepth rearDepthTime rearDepthPose'
    if packet.get('reset'):
        fields+=' boxes width profile surfaces challenge motionKind motionSeed'
    print(json.dumps({k:r[k] for k in fields.split()},allow_nan=False))
`;
  const child=spawn(process.env.PYTHON||'.venv_mac/bin/python',['-u','-c',bridge],{stdio:['pipe','pipe','inherit']});
  await once(child,'spawn');
  const exit=once(child,'exit');
  const packets=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  return {
    async send(cmd){
      child.stdin.write(JSON.stringify({...cmd,ticks:dt/20})+'\n');
      const line=await packets.next();
      assert.ok(!line.done,'Native session exited before returning a packet');
      return JSON.parse(line.value);
    },
    async close(){child.stdin.end();assert.equal((await exit)[0],0)}
  };
}
async function wasm(dt,site,sense){
  const dir=resolve(site||'.mac-cache/site');
  const {drive,config}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')).href);
  const fetch=globalThis.fetch;
  try{
    globalThis.fetch=async url=>{
      if(String(url).startsWith('./controller.json'))return new Response(readFileSync(resolve(dir,'controller.json')));
      if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
      throw Error('Unexpected asset '+url);
    };
    await config();
  }finally{globalThis.fetch=fetch}
  let ms=0;
  const original=Object.getOwnPropertyDescriptor(performance,'now');
  Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
  return {
    send(cmd){ms+=dt;return drive({course:'nav_hub',...cmd,...(sense?{stairPolicy:process.env.D1_TEST_ARC==='1'?'arc':process.env.D1_TEST_ORBIT==='1'?'orbit':'sense'}:{})})},
    close(){if(original)Object.defineProperty(performance,'now',original);else delete performance.now}
  };
}

const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const boxGap=(p,b)=>Math.hypot(Math.max(0,Math.abs(p.x-b.x)-b.hx),Math.max(0,Math.abs(p.y-b.y)-b.hy));
const rounded=x=>Number.isFinite(x)?+x.toFixed(4):null;
// Only this allowlist crosses the observation boundary. The scene ID, motion
// model, seed, time offsets and actor poses are evaluator data.
function observation(packet,frontOnly){
  const {x,y,t,yaw,pitch,roll,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose}=packet;
  const {rearDepth,rearDepthTime,rearDepthPose}=packet;
  assert.ok([x,y,t,yaw,pitch,roll,speed,lateral_speed,gyro_z].every(Number.isFinite));
  // Mask only sensor returns, retaining the physical scan's timing and pose.
  // The unmodified simulator still sees and collides with the pedestrian.
  if(frontOnly)assert.notEqual(rearDepth,undefined,'Rebuild SITE with the rear sensor');
  return {x,y,t,yaw,pitch,roll,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose,
    rearDepth:frontOnly&&rearDepth?rearDepth.map(()=>3):rearDepth,rearDepthTime,rearDepthPose};
}

async function trial({send},challenge,motionSeed,{opt,cases,dt,goal,trackPeople}){
  const mode=opt.mode,engine=opt.native?'native':'wasm';
  const scene={challenge,motionSeed};
  if(trackPeople)scene.peopleReact=!opt['no-react'];
  let p=await send({...scene,reset:true});
  assert.equal(p.status,'ready');
  assert.equal(p.challenge,challenge);
  assert.equal(p.motionSeed,motionSeed);
  assert.equal(p.motionTime,0);
  assert.ok(p.movers.length>0,'Dynamic scene is missing its actors');
  const initial=p.movers.map(({x,y})=>({x,y}));
  const kind=p.motionKind;
  assert.ok(cases.includes(kind));
  if(challenge!=='random')assert.equal(kind,challenge);
  assert.ok(p.boxes.every(b=>!['cart','person','temporary'].includes(b.kind)));
  const planner=makePlanner(p.boxes,floorBounds(p),p.surfaces);
  const frontOnly=mode==='front',policy=frontOnly?'density':mode;
  const nav=new PointNavigator(planner,'astar',policy);
  assert.ok(nav.select(odometry(p,observation(p,frontOnly),opt.sense),goal),'Choose a reachable, unobstructed goal');
  if(!trackPeople)assert.equal(nav.path.length,2,'Global path must be the same unobstructed segment');
  assert.equal(!!nav.local,mode!=='classic','Wrong local policy');
  const people=trackPeople?.(nav.path,goal,dt/1000,scene.peopleReact);
  const planned=nav.result.length;
  let travel=0,minGap=Infinity,staticGap=Infinity,closestAt=0,motionTime=0,moved=false;
  let peakSpeed=0,peakVy=0,peakYaw=0,peakPitch=0,peakRoll=0,peakOffset=0;
  let sideCmd=0,yawCmd=0,approachCmd=Infinity,firstSlow=null,waiting=0;
  let inferences=0,maxMix=0,lastFrame=-Infinity,lastRear=-Infinity,frames=0,invalid=0;
  const trace=[];
  for(let tick=0;;tick++){
    const r=observation(p,frontOnly),timeout=tick*dt>=45000;
    if(!people)assert.equal(p.movers.length,kind==='traffic'?2:1);
    assert.ok(p.movers.every(b=>[b.x,b.y,b.hx,b.hy,b.vx,b.vy].every(Number.isFinite)&&b.hx>0&&b.hy>0));
    assert.ok(Number.isFinite(p.motionTime)&&p.motionTime>=motionTime);
    motionTime=p.motionTime;
    moved ||= p.movers.some((b,i)=>dist(b,initial[i])>.1);
    const gap=people?people.observe(p.movers,r):Math.min(...p.movers.map(b=>boxGap(r,b)));
    if(gap<minGap){minGap=gap;closestAt=r.t}
    staticGap=Math.min(staticGap,planner.clearance(r));
    peakSpeed=Math.max(peakSpeed,Math.abs(r.speed));
    peakVy=Math.max(peakVy,Math.abs(r.lateral_speed));
    peakYaw=Math.max(peakYaw,Math.abs(r.gyro_z));
    peakPitch=Math.max(peakPitch,Math.abs(r.pitch));
    peakRoll=Math.max(peakRoll,Math.abs(r.roll));
    if(Math.abs(r.y)>Math.abs(peakOffset))peakOffset=r.y;
    if(r.navDepth===null)invalid++;
    else{
      assert.equal(r.navDepth.length,13);
      assert.ok(r.navDepth.every(z=>Number.isFinite(z)&&z>=.18&&z<=4));
      assert.ok(r.navDepthPose?.length===3&&r.navDepthPose.every(Number.isFinite));
      assert.ok(r.navDepthTime>=lastFrame&&r.navDepthTime<=r.t+1e-6&&r.t-r.navDepthTime<=.100001);
      if(r.navDepthTime>lastFrame){lastFrame=r.navDepthTime;frames++}
    }
    if(p.rearDepth!=null){
      assert.equal(p.rearDepth.length,33);
      assert.ok(p.rearDepth.every(z=>Number.isFinite(z)&&z>=0&&z<=3));
      assert.ok(r.rearDepthPose?.length===3&&r.rearDepthPose.every(Number.isFinite));
      assert.ok(r.rearDepthTime>=lastRear&&r.rearDepthTime<=r.t+1e-6&&r.t-r.rearDepthTime<=.100001);
      lastRear=r.rearDepthTime;
    }
    const cmd=timeout?null:nav.step(odometry(p,r,opt.sense));
    const mix=nav.local?.mix??0;
    assert.ok(mix>=0&&mix<=1);
    maxMix=Math.max(maxMix,mix);
    inferences=Math.max(inferences,nav.local?.inferences??0);
    // Read diagnostics only after inference. Never pass them back to navigation.
    const diagnostics=people?{protecting:!!nav.local?.protecting}:null;
    if(people&&policy==='density'){
      diagnostics.density=nav.local.density;
      diagnostics.risk=nav.local.risk;
    }
    if(opt.trace&&people){
      diagnostics.rearLimited=!!nav.local?.rearLimited;
      diagnostics.rearMargin=Number.isFinite(nav.local?.rearMargin)?nav.local.rearMargin:null;
      if(frontOnly)diagnostics.rawRearDepth=p.rearDepth;
    }
    if(opt.trace)trace.push({...r,cmd,mix,inferences,motionTime,movers:p.movers,gap:rounded(gap),...diagnostics});
    if(timeout||!nav.active)break;
    people?.measure(p.movers,r,cmd,gap,diagnostics);
    const {speed,vy,yaw_rate}=cmd;
    assert.ok(speed>=-.45&&speed<=.8&&Math.abs(vy)<=.25&&Math.abs(yaw_rate)<=.7,'Invalid command');
    sideCmd=Math.max(sideCmd,Math.abs(vy));
    yawCmd=Math.max(yawCmd,Math.abs(yaw_rate));
    // Exclude startup and final braking. Count low-speed commands while
    // moving and full stops after the robot first exceeded 0.2 m/s.
    if(dist(r,goal)>1){
      if(r.speed>.2&&speed<.65&&firstSlow===null)firstSlow=r.t;
      if(gap<1.6&&r.speed>.2)approachCmd=Math.min(approachCmd,speed);
      if(peakSpeed>.2&&Math.hypot(r.speed,r.lateral_speed)<.045&&Math.abs(r.gyro_z)<.09)waiting+=dt/1000;
    }
    p=await send({...scene,speed,vy,yaw_rate});
    travel+=dist(r,p);
  }
  const error=dist(p,goal),clearance=Math.min(minGap,staticGap);
  if(p.t>(people?3:1))assert.ok(moved,'The dynamic obstacle never started moving');
  const state=['collision','fallen','finish'].includes(p.status)?p.status:nav.active?'timeout':nav.state;
  const stopped=Math.hypot(p.speed,p.lateral_speed)<.045&&Math.abs(p.gyro_z)<.09;
  const success=state==='arrived'&&error<=.15&&stopped;
  const row={engine,mode,dt,challenge,kind,seed:motionSeed,goal,state,stopped,success,
    seconds:rounded(p.t),motionTime:rounded(motionTime),error:rounded(error),
    planned:rounded(planned),travel:rounded(travel),replans:nav.replans,
    minGap:rounded(minGap),closestAt:rounded(closestAt),staticGap:rounded(staticGap),
    clearance:rounded(clearance),envelopeOK:clearance>planner.radius,
    peakSpeed:rounded(peakSpeed),peakVy:rounded(peakVy),peakYaw:rounded(peakYaw),
    peakPitch:rounded(peakPitch),peakRoll:rounded(peakRoll),peakOffset:rounded(peakOffset),
    sideCmd:rounded(sideCmd),yawCmd:rounded(yawCmd),approachCmd:rounded(approachCmd),
    firstSlow:rounded(firstSlow),waiting:rounded(waiting),frames,invalid,maxMix:rounded(maxMix),inferences};
  if(people)Object.assign(row,people.results());
  if(opt.sense)Object.assign(row,{senseCounts:p.senseCounts,poseError:dist(p,odometry(p,{},true))});
  console.log(JSON.stringify(opt.trace?{...row,trace}:row));
  return success&&row.envelopeOK;
}

// The cart and pedestrian suites share the exact observation boundary, clock,
// success criterion and controller. Only the simulator receives scene options.
export async function runTrials(cases,trackPeople,extraCases=[],separateCases=[]){
  const flag={type:'boolean'};
  const {values:opt,positionals}=parseArgs({allowPositionals:true,options:{
    native:flag,sense:flag,trace:flag,strict:flag,mode:{type:'string',default:trackPeople?'people':'motion'},
    dt:{type:'string',default:'60'},case:{type:'string'},seeds:{type:'string',default:'42'},
    ...(trackPeople?{'no-react':flag,goal:{type:'string'}}:{})
  }});
  assert.ok(positionals.length<=1,'Expected a single site directory');
  const dt=Number(opt.dt);
  assert.ok([20,40,60,80].includes(dt),'Choose a multiple of the 20 ms tick up to 80 ms');
  assert.ok(['motion','ppo','classic'].includes(opt.mode)||(trackPeople&&['people','density','front'].includes(opt.mode)),'Unknown local policy');
  assert.match(opt.seeds,/^\d{1,6}(,\d{1,6})*$/,'Expected comma-separated seeds in 0..999999');
  const seeds=opt.seeds.split(',').map(Number);
  const all=[...cases,...extraCases];
  const supported=[...all,...separateCases];
  const selected=opt.case===undefined?cases:trackPeople&&opt.case==='all'?all:[opt.case];
  for(const name of selected)assert.ok(supported.includes(name)||(!trackPeople&&name==='random'),'Unknown challenge');
  const xy=(opt.goal??'4.8,0').split(',');
  assert.ok(xy.length===2&&xy.every(v=>v.trim()&&Number.isFinite(Number(v))),'Expected --goal=x,y');
  const goal={x:Number(xy[0]),y:Number(xy[1])};
  const sim=await (opt.native?native(dt,opt.sense):wasm(dt,positionals[0],opt.sense));
  let failures=0;
  try{
    for(const seed of seeds)for(const challenge of selected){
      if(!await trial(sim,challenge,seed,{opt,cases:supported,dt,goal,trackPeople}))failures++;
    }
  }finally{await sim.close()}
  if(opt.strict&&failures)process.exitCode=1;
}
if(import.meta.main)await runTrials(['cross','oncoming','pause','traffic']);
