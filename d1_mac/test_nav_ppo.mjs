// From the repo root: node d1_mac/test_nav_ppo.mjs SITE [--native] [--classic]
// [--method=astar] [--case=LABEL] [--dt=60] [--goals|--holdout|--combined] [--trace]
// JSONL. Distances are metres, time is simulated seconds, angles are degrees,
// rates are rad/s. Neither the planner nor the controller sees temporary boxes.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {PointNavigator} from './nav_control.js';
import {makePlanner,floorBounds,navMethods} from './nav_planner.js';
import {hubDestinations} from './nav_map.js';

const bool={type:'boolean'};
const {values:options,positionals}=parseArgs({allowPositionals:true,options:{
  native:bool,classic:bool,trace:bool,goals:bool,holdout:bool,combined:bool,
  dt:{type:'string',default:'60'},method:{type:'string',default:'astar'},case:{type:'string'}
}});
const dt=Number(options.dt),method=options.method;
const mode=options.classic?'classic':'ppo',engine=options.native?'native':'wasm';
assert.ok([20,40,60,80].includes(dt),'Choose a multiple of the 20 ms tick up to 80 ms');
assert.ok(Object.hasOwn(navMethods,method),'Unknown planner');
assert.ok([options.goals,options.holdout,options.combined].filter(Boolean).length<=1,'Choose one suite');
assert.ok(positionals.length<=1,'Expected a single site directory');
const demos=['left','right','center','pair'];
const holdout=Array.from({length:6},(_,i)=>'hold'+(i+1));
const goals=Object.keys(hubDestinations).filter(k=>k!=='home');
// Selected from nominal routes before testing local avoidance. The learned
// planners reach E through a different corridor from A*, which misses the box.
const learned=['qlearn','sarsa'].includes(method);
const combined={
  north1:{challenge:'pair',goal:{x:-1,y:11}},
  north2:{challenge:'pair',goal:{x:2,y:14}},
  ...(learned?{west:{challenge:'right',goal:hubDestinations.E}}:{})
};
const labels=options.case?[options.case]:options.goals?goals:options.holdout?holdout:
  options.combined?Object.keys(combined):demos;
for(const k of labels)assert.ok(['off',...goals,...demos,...holdout,...Object.keys(combined)].includes(k),'Unknown case '+k);

// Each simulator receives the same held commands. The native side has no
// route or target. Reuse its process to avoid repeated Python imports.
async function native(){
  const bridge=`
import json,sys
from d1_mac.drive_server import Session, DT
for line in sys.stdin:
    req = json.loads(line)
    if req.get('reset'):
        s = Session('nav_hub', challenge=req['challenge'])
    else:
        s.command(req, s.p.tick*DT)
        for _ in range(req['ticks']):
            s.step(s.p.tick*DT)
    r = s.snapshot()
    fields = 'x y t yaw pitch speed lateral_speed gyro_z status navDepth navDepthTime navDepthPose challenge'
    if req.get('reset'):
        fields += ' boxes width profile surfaces'
    print(json.dumps({k:r[k] for k in fields.split()}, allow_nan=False))
`;
  const child=spawn(process.env.PYTHON||'.venv_mac/bin/python',['-u','-c',bridge],
                    {stdio:['pipe','pipe','inherit']});
  await once(child,'spawn');
  const exit=once(child,'exit');
  const packets=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  return {
    async send(cmd){
      child.stdin.write(JSON.stringify({...cmd,ticks:dt/20})+'\n');
      const line=await packets.next();
      assert.ok(!line.done,'Native Session exited without a packet');
      return JSON.parse(line.value);
    },
    async close(){child.stdin.end();assert.equal((await exit)[0],0)}
  };
}
async function wasm(){
  const dir=resolve(positionals[0]||'.mac-cache/site');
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
    send(cmd){ms+=dt;return drive({course:'nav_hub',...cmd})},
    close(){if(original)Object.defineProperty(performance,'now',original);else delete performance.now}
  };
}

const xy=p=>({x:p.x,y:p.y});
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const rounded=x=>Number.isFinite(x)?+x.toFixed(4):null;
const boxGap=(p,b)=>Math.hypot(Math.max(0,Math.abs(p.x-b.x)-b.hx),Math.max(0,Math.abs(p.y-b.y)-b.hy));
// Sample at <=2 cm spacing. The reported gap is an upper bound on the
// closest approach of the global centreline to an uncharted obstacle.
function plannedGap(path,boxes){
  let gap=Infinity;
  for(let i=1;i<path.length&&boxes.length;i++){
    const a=path[i-1],b=path[i],n=Math.max(1,Math.ceil(dist(a,b)/.02));
    for(let j=0;j<=n;j++){
      const p={x:a.x+(b.x-a.x)*j/n,y:a.y+(b.y-a.y)*j/n};
      for(const box of boxes)gap=Math.min(gap,boxGap(p,box));
    }
  }
  return gap;
}
function observation(r){
  const {x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose}=r;
  assert.ok([x,y,t,yaw,pitch,speed,lateral_speed,gyro_z].every(Number.isFinite));
  return {x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose};
}
async function trial({send},label){
  const combo=combined[label];
  const challenge=combo?.challenge??(goals.includes(label)?'off':label);
  const goal=combo?.goal??hubDestinations[label]??(challenge==='pair'?{x:-2.15,y:7.9}:{x:4.8,y:0});
  const initial=await send({challenge,reset:true});
  assert.equal(initial.status,'ready');
  assert.equal(initial.challenge,challenge);
  const temporary=initial.boxes.filter(b=>b.kind==='temporary');
  assert.equal(temporary.length,challenge==='off'?0:challenge==='pair'?2:1);
  const planner=makePlanner(initial.boxes.filter(b=>b.kind!=='temporary'),floorBounds(initial),initial.surfaces);
  const nav=new PointNavigator(planner,method,mode);
  let r=observation(initial);
  assert.ok(nav.select(r,goal),label+' no global plan');
  const plannedPath=nav.path.map(xy),planned=nav.result.length;
  const learnedSteps=nav.result.learnedSteps,plannedTempGap=plannedGap(plannedPath,temporary);
  if(temporary.length)assert.ok(plannedTempGap<=.4,label+' route bypasses the challenge');
  if(combo){
    assert.ok(plannedPath.length>=4,label+' expected at least two global turns');
    if(learned)assert.ok(learnedSteps>0,label+' did not use the learned global policy');
  }else if(temporary.length)assert.equal(plannedPath.length,2);
  let clearance=Infinity,tempGap=Infinity,peakPitch=0,travel=0,peakSpeed=0,peakVy=0,peakYaw=0;
  let sideCmd=0,yawCmd=0,approachCmd=Infinity,peakOffset=0;
  let frames=0,invalid=0,lastFrame=-Infinity,maxMix=0,inferences=0;
  const limitMs=temporary.length&&!combo?45000:180000;
  const trace=[];
  let nextSampleMs=0;
  for(let tick=0;;tick++){
    const elapsed=tick*dt,timeout=elapsed>=limitMs;
    const gap=Math.min(...temporary.map(b=>boxGap(r,b)));
    tempGap=Math.min(tempGap,gap);
    clearance=Math.min(clearance,planner.clearance(r),gap);
    peakPitch=Math.max(peakPitch,Math.abs(r.pitch));
    peakSpeed=Math.max(peakSpeed,Math.abs(r.speed));
    peakVy=Math.max(peakVy,Math.abs(r.lateral_speed));
    peakYaw=Math.max(peakYaw,Math.abs(r.gyro_z));
    if(temporary.length&&!combo){
      const offset=((goal.x-initial.x)*(r.y-initial.y)-(goal.y-initial.y)*(r.x-initial.x))/dist(initial,goal);
      if(Math.abs(offset)>Math.abs(peakOffset))peakOffset=offset;
    }
    if(r.navDepth===null)invalid++;
    else{
      assert.equal(r.navDepth.length,13);
      assert.ok(r.navDepth.every(z=>Number.isFinite(z)&&z>=.18&&z<=4));
      assert.ok(r.navDepthPose?.length===3&&r.navDepthPose.every(Number.isFinite),'Missing camera pose');
      assert.ok(r.navDepthTime>=lastFrame&&r.navDepthTime<=r.t+1e-6&&r.t-r.navDepthTime<=.100001);
      if(r.navDepthTime>lastFrame){lastFrame=r.navDepthTime;frames++}
    }
    const cmd=timeout?null:nav.step(r);
    const mix=nav.local?.mix??0;
    assert.ok(mix>=0&&mix<=1);
    maxMix=Math.max(maxMix,mix);
    inferences=Math.max(inferences,nav.local?.inferences??0);
    if(options.trace&&(elapsed>=nextSampleMs||timeout||!nav.active)){
      trace.push({...r,cmd,mix,inferences});
      nextSampleMs+=120;
    }
    if(timeout||!nav.active)break;
    const {speed,vy,yaw_rate}=cmd;
    assert.ok(speed>=-.45&&speed<=.8&&Math.abs(vy)<=.25&&Math.abs(yaw_rate)<=.7,'Out-of-range command');
    sideCmd=Math.max(sideCmd,Math.abs(vy));
    yawCmd=Math.max(yawCmd,Math.abs(yaw_rate));
    // Exclude starting turns and the final braking zone. Report the slowest
    // forward request near a temporary obstacle while already in motion.
    if(gap<1.6&&dist(r,goal)>1&&r.speed>.20)approachCmd=Math.min(approachCmd,speed);
    const next=observation(await send({challenge,speed,vy,yaw_rate}));
    travel+=dist(r,next);
    r=next;
  }
  const error=dist(r,goal),state=['collision','fallen','finish'].includes(r.status)?r.status:nav.active?'timeout':nav.state;
  const stopped=Math.hypot(r.speed,r.lateral_speed)<.045&&Math.abs(r.gyro_z)<.09;
  const success=state==='arrived'&&error<=.15&&stopped;
  const row={engine,method,mode,dt,label,challenge,goal,state,success,seconds:rounded(r.t),error:rounded(error),
    turns:plannedPath.length-2,learnedSteps,plannedTempGap:rounded(plannedTempGap),
    planned:rounded(planned),travel:rounded(travel),replans:nav.replans,
    clearance:rounded(clearance),tempGap:rounded(tempGap),envelopeOK:clearance>planner.radius,
    peakPitch:rounded(peakPitch),peakSpeed:rounded(peakSpeed),peakVy:rounded(peakVy),peakYaw:rounded(peakYaw),
    sideCmd:rounded(sideCmd),yawCmd:rounded(yawCmd),peakOffset:temporary.length&&!combo?rounded(peakOffset):null,
    approachCmd:rounded(approachCmd),slowed:approachCmd<.65,frames,invalid,maxMix:rounded(maxMix),inferences,
    ...(options.trace?{plannedPath,temporary,trace}:{})};
  console.log(JSON.stringify(row));
  return {label,challenge,success,state,frames,inferences,maxMix,envelopeOK:row.envelopeOK};
}

const sim=await (options.native?native():wasm());
const results=[];
try{
  for(const label of labels)results.push(await trial(sim,label));
}finally{await sim.close()}
// Classic tracking has no perception of uncharted obstacles. Run all trials
// and preserve those failures in the output rather than aborting at contact.
for(const {label,challenge,success,state,frames,inferences,maxMix,envelopeOK} of results){
  if(!options.classic)assert.ok(envelopeOK,label+' inside the 0.62 m planning envelope');
  assert.ok(frames>1,label+' camera did not refresh');
  if(!options.classic||challenge==='off')assert.ok(success,label+' '+state);
  if(options.classic)assert.equal(maxMix,0);
  else if(challenge!=='off')assert.ok(inferences>0&&maxMix>0,label+' PPO was not active');
}
