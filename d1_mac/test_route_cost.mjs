// Collect on-policy physics for one route option, or evaluate a frozen planner.
// No scenario ID, endpoint ID or privileged obstacle enters the learned model.
import {parseArgs} from 'node:util';
import assert from 'node:assert/strict';
import {native,wasm} from './nav_test_bridge.mjs';
import {makePlanner,floorBounds} from './nav_planner.js';
import {PointNavigator} from './nav_control.js';
import {planLinks} from './nav_links.js';

const {values:o,positionals}=parseArgs({allowPositionals:true,options:{
  native:{type:'boolean'},trace:{type:'boolean'},strict:{type:'boolean'},
  set:{type:'string',default:'bench'},shard:{type:'string',default:'0/1'},
  dt:{type:'string'},only:{type:'string'},mode:{type:'string',default:'learned'}}});
const [id,count]=o.shard.split('/').map(Number);
const engine=o.native?'native':'wasm',tasks=[];
const hub='linkHub',chain='linkChain',roll='linkRoll';
const cases=['ground','step','step+jump','jump'];
const method='astar';
function add(map,x,y,dt,choice,preference='balanced',name=map){
  if(o.only&&!o.only.split(',').includes(name)||o.dt&&+o.dt!==dt)return;
  tasks.push({map,x,y,dt,choice,preference,name});
}
function sample(map,x,y,dt,arms=cases){
  for(const action of arms)add(map,x,y,dt,map===roll?action.replace('step','roll'):action);
}
const periods=[60,40,80,20];
if(o.set==='train'){
  for(const dt of periods){
    for(const x of [15.25,15.75,14.75,16.25]){
      for(const m of [hub,chain,roll])sample(m,x,-8,dt);
    }
    for(const [x,y] of [[15.8,-8.65],[15,-7.55],[16.25,-7.15]]){
      sample(hub,x,y,dt,['ground','jump']);
      sample(chain,x,y,dt,['ground','step+jump']);
    }
    sample('linkBlock',15.1,-8.25,dt,['jump']);
    sample('linkRisk',15.25,-8,dt,['jump']);
  }
}else if(o.set==='sweep'){
  // Denser sampling of short approaches where steering work dominates.
  for(const dt of periods)for(const x of [14.9,15.15,15.4,15.65,16,16.1]){
    sample(hub,x,-8,dt,['ground','jump']);
  }
}else if(o.set==='blind'){
  for(const [x,y] of [[14.95,-8.14],[15.33,-7.78],[15.84,-8.18],[16.15,-7.75]]){
    for(const dt of [60,40])for(const m of [hub,chain,roll])sample(m,x,y,dt);
  }
}else if(o.set==='remaining'){
  for(const [x,y] of [[15.1,-8],[15.9,-8],[15.6,-8.37],[16.05,-7.42],[15.5,-8]]){
    for(const dt of x===15.5?periods:[60,40]){
      sample(hub,x,y,dt,['step','step+jump']);
      for(const map of [chain,roll])sample(map,x,y,dt,['step','jump']);
    }
  }
}else if(o.set==='held'){
  for(const [x,y] of [[15.1,-8],[15.9,-8],[15.6,-8.37],[16.05,-7.42]]){
    for(const dt of [60,40]){
      sample(hub,x,y,dt,['ground','jump']);
      sample(chain,x,y,dt,['ground','step+jump']);
      sample(roll,x,y,dt,['ground','roll+jump']);
    }
  }
}else if(o.set==='pairs'){
  for(const dt of periods){
    sample(hub,15.5,-8,dt,['ground','jump']);
    sample(chain,15.5,-8,dt,['ground','step+jump']);
    sample(roll,15.5,-8,dt,['ground','roll+jump']);
  }
}else{
  assert.equal(o.set,'bench');
  for(const dt of periods){
    for(const [m,name,p] of [[hub,'hub','balanced'],[hub,'eco','eco'],[chain,'chain','balanced'],[roll,'roll','balanced'],
       ['linkBlock','block','balanced'],['linkRisk','tight','balanced'],['linkRisk','fast','fast'],[hub,'ground','ground']]){
      if(dt!==60&&!['eco','chain','roll'].includes(name))continue;
      add(m,15.5,-8,dt,null,p,name);
    }
  }
}

function observe({x,y,yaw,pitch,t,speed,lateral_speed,gyro_z,status,rail,jumpPhase}){
  return {x,y,yaw,pitch,t,speed,lateral_speed,gyro_z,status,rail,jumpPhase};
}
const round=v=>+v.toFixed(6);
const key=p=>p.edges.map(e=>e.action).join('+')||'ground';
function describe(p){
  return {option:key(p),length:round(p.length),legs:p.legs.map(l=>[l.distance,l.turn,l.floor,l.bends].map(round)),
    margins:p.edges.map(e=>round(e.margin)),heights:p.edges.map(e=>round(e.rail.hz*2)),
    predicted:p.pred??null};
}
async function run(sim,task){
  const {dt,map:challenge,x,y,choice,preference}=task;
  let p=await sim.send({reset:true,challenge}),r=observe(p);
  const boxes=p.boxes.filter(b=>b.kind!=='temporary');
  const planner=makePlanner(boxes,floorBounds(p),p.surfaces);
  const n=new PointNavigator(planner,method);
  n.links=boxes.filter(b=>b.kind==='hurdle');n.preference=preference;
  n.periodMs=dt;n.costMode=choice?'collect':o.mode;
  if(choice)n.routeChoice=routes=>routes.find(q=>key(q)===choice);
  assert.ok(n.select(r,{x,y}),JSON.stringify(task));
  const trip=n.trip,plan=trip.selected,decision=key(plan);
  if(choice)assert.equal(decision,choice);
  const routes=trip.routes??[trip.ground,trip.alternative].filter(Boolean);
  const replay=o.trace?{base:{course:'nav_hub',boxes:p.boxes,surfaces:p.surfaces,profile:p.profile,width:p.width,route:plan.path},frames:[]}:null;
  let dist=0,peak=0,air=false;
  while(n.active&&r.t<95){
    const cmd=n.step(r);
    if(replay){
      if(trip.selected!==plan&&!replay.change)replay.change={t:r.t,path:n.path};
      replay.frames.push({...r,poses:p.poses,movers:p.movers,roll:p.roll,z:p.z,work:p.workJ,phase:trip.phase,airborne:p.airborne,bottom:p.bottom});
    }
    if(!n.active)break;
    p=await sim.send({challenge,...cmd});
    const next=observe(p);
    dist+=Math.hypot(next.x-r.x,next.y-r.y);
    r=next;air||=p.airborne&&p.jumpPhase==='tuck';
    peak=Math.max(peak,Math.abs(p.pitch));
  }
  const error=Math.hypot(r.x-x,r.y-y);
  const success=n.state==='arrived'&&error<.15&&Math.hypot(r.speed,r.lateral_speed)<.045;
  const actual=trip.history.filter(e=>e.type==='clear').map(e=>e.action).join('+')||'ground';
  const veto=trip.history.find(e=>e.type==='veto')?.reason??null;
  assert.ok(p.landing,'Landing monitor missing');
  const row={...task,engine,mode:n.costMode,decision,actual,veto,success,completed:success&&!veto&&actual===decision,state:n.state,
    seconds:round(r.t),distance:round(dist),joules:round(p.workJ),pitch:round(peak),error:round(error),air,landing:p.landing,
    route:describe(plan),candidates:choice?undefined:routes.map(describe),events:trip.history.map(e=>[e.type,e.action,e.reason,...[e.t,e.x,e.y].map(round)])};
  console.log(JSON.stringify(replay?{...row,...replay}:row));
  if(o.strict){
    assert.ok(success,task.name);
    assert.equal(air,actual.includes('jump'));
    assert.equal(!!p.landing.count,air);
    if(challenge==='linkBlock')assert.ok(!air&&(veto==='landing'||decision==='ground'));
  }
}
let sim,period;
try{
  for(const [i,t] of tasks.entries()){
    if(i%count!==id)continue;
    if(period!==t.dt){
      if(sim)await sim.close();
      period=t.dt;sim=o.native?await native(period,o.trace):await wasm(period,positionals[0]);
    }
    await run(sim,t);
  }
}finally{if(sim)await sim.close()}
