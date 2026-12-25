// Collect on-policy physics for one route option, or evaluate a frozen planner.
// No scenario ID, endpoint ID or privileged obstacle enters the learned model.
import {parseArgs} from 'node:util';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {native,wasm} from './nav_test_bridge.mjs';
import {makePlanner,floorBounds} from './nav_planner.js';
import {PointNavigator} from './nav_control.js';
import {energyFeatures} from './nav_energy_features.js';

const {values:o,positionals}=parseArgs({allowPositionals:true,options:{
  native:{type:'boolean'},trace:{type:'boolean'},strict:{type:'boolean'},
  set:{type:'string',default:'bench'},shard:{type:'string',default:'0/1'},stops:{type:'string'},
  dt:{type:'string'},only:{type:'string'},jobs:{type:'string'},mode:{type:'string',default:'energy'},coefficients:{type:'string'}}});
// A different calibration changes the prediction target. Only collect
// forced routes until the cost head has been fitted to the new target.
const motorParameters=o.coefficients?JSON.parse(readFileSync(o.coefficients,'utf8')):undefined;
if(o.coefficients)assert.ok(o.native&&o.set.startsWith('energy')&&motorParameters);
assert.ok(['legacy','learned','energy','robust','peak','mean'].includes(o.mode));
if(o.stops)assert.ok(o.set==='bench'&&/^[0-4]$/.test(o.stops));
const [id,count]=o.shard.split('/').map(Number);
const engine=o.native?'native':'wasm',tasks=[];
const hub='linkHub',chain='linkChain',roll='linkRoll';
const cases=['ground','step','step+jump','jump'];
const method='astar';
function add(map,x,y,dt,choice,preference='balanced',name=map,experiment={}){
  if(o.only&&!o.only.split(',').includes(name)||o.dt&&+o.dt!==dt)return;
  tasks.push({map,x,y,dt,choice,preference,name,...experiment});
}
function sample(map,x,y,dt,arms=cases){
  for(const action of arms)add(map,x,y,dt,map===roll?action.replace('step','roll'):action);
}
const periods=[60,40,80,20];
if(o.jobs){
  assert.ok(!o.coefficients);
  for(const line of readFileSync(o.jobs,'utf8').trim().split('\n'))tasks.push(JSON.parse(line));
  assert.ok(o.native||tasks.every(t=>!t.domain&&!t.choice&&!t.mu));
}else if(o.set.startsWith('energy')){
  // Train, paired perturbations and sealed targets have disjoint endpoints.
  const collect=(map,x,y,dt,arms=cases,stops=0,mu=null)=>{
    for(const a of arms)add(map,x,y,dt,map===roll?a.replace('step','roll'):a,'eco',map,{stops,mu});
  };
  if(o.set==='energyTrain'){
    for(const dt of periods){
      for(const [x,y] of [[14.75,-8],[15.25,-8],[15.75,-8],[16.25,-8],[15,-7.55],[15.8,-8.65],[16.25,-7.15]]){
        // Shared geometry across maps is sampled once per distinct path.
        collect(hub,x,y,dt,['ground','jump']);
        collect(chain,x,y,dt,['ground','step','step+jump']);
        collect(roll,x,y,dt,['roll','roll+jump']);
        if(y===-8)collect(chain,x,y,dt,['jump']);
      }
    }
  }else if(o.set==='energySweep'){
    for(const dt of periods)for(const x of [14.9,15.15,15.4,15.65,16,16.1])
      collect(hub,x,-8,dt,['ground','jump']);
  }else if(o.set==='energyFinal'){
    for(const dt of [40,60])for(const [x,y] of [[14.82,-8.05],[15.21,-7.72],[15.69,-8.3],[16.08,-7.62]])
      for(const m of [hub,chain,roll])collect(m,x,y,dt);
  }else if(o.set==='energyBends'){
    assert.ok(o.native);
    for(const dt of [40,60]){
      for(const [stops,mu] of [[2,null],[4,null],[0,.54],[2,.78],[4,.54]]){
        collect(chain,15.75,-8,dt,['step+jump'],stops,mu);
        collect(roll,15.25,-8,dt,['roll'],stops,mu);
      }
    }
  }else if(o.set==='energyCruise'){
    assert.ok(o.native);
    // Vary friction without any scheduled holds on the same five training paths.
    for(const dt of [40,60])for(const [map,x,y,arm] of [
      [hub,15,-7.55,'ground'],[chain,15.75,-8,'ground'],[hub,15.8,-8.65,'jump'],
      [chain,15.75,-8,'step+jump'],[roll,15.25,-8,'roll']]){
      for(const mu of [.62,.70,.78,.86])collect(map,x,y,dt,[arm],0,mu);
    }
  }else if(o.set==='energyAudit'){
    assert.ok(o.native);
    for(const dt of [40,60])for(const [map,x,y,arm] of [
      [hub,15.12,-7.84,'ground'],[hub,15.12,-7.84,'jump'],
      [chain,15.87,-8.24,'ground'],[chain,15.87,-8.24,'step+jump']]){
      for(const [stops,mu] of [[0,null],[0,.58],[0,.68],[0,.76],[3,.68]])collect(map,x,y,dt,[arm],stops,mu);
    }
  }else if(o.set==='energyGrip'){
    assert.ok(o.native);
    for(const dt of [60,40])for(const [map,x,y,arm] of [
      [hub,15.42,-7.92,'ground'],[hub,15.42,-7.92,'jump'],
      [chain,15.94,-8.15,'ground'],[chain,15.94,-8.15,'step+jump']]){
      for(const [stops,mu] of [[0,null],[3,null],[0,.70],[3,.59]])collect(map,x,y,dt,[arm],stops,mu);
    }
  }else if(o.set==='energyProbe'){
    assert.ok(o.native);
    for(const dt of periods)for(const [map,x,y,arm] of [
      [hub,15,-7.55,'ground'],[chain,15.75,-8,'ground'],
      [hub,15.8,-8.65,'jump'],[chain,15.75,-8,'step+jump']]){
      for(const mu of [null,.54,.78])collect(map,x,y,dt,[arm],0,mu);
    }
  }else if(o.set==='energyStress'||o.set==='energyShift'){
    assert.ok(o.native,'Friction sweep requires the native physics bridge');
    const test=o.set==='energyShift';
    for(const dt of [40,60]){
      for(const [map,x,y,arm] of test?
        [[hub,15.47,-7.64,'ground'],[chain,16.07,-8.12,'ground'],[hub,15.47,-7.64,'jump']]:
        [[hub,15,-7.55,'ground'],[chain,15.75,-8,'ground'],[hub,15.8,-8.65,'jump']]){
        if(test)collect(map,x,y,dt,[arm]);
        for(const [stops,mu] of test?[[3,null],[0,.64],[3,.64]]:[[2,null],[4,null],[0,.54],[2,.78],[4,.54]])
          collect(map,x,y,dt,[arm],stops,mu);
      }
    }
  }else if(o.set==='energyBlind'||o.set==='energyRef'){
    const ref=o.set==='energyRef';
    for(const dt of ref?periods:[60,40]){
      for(const [x,y] of ref?[[15.5,-8]]:[[14.86,-7.85],[15.36,-8.25],[15.97,-7.57],[16.12,-8.38]]){
        for(const m of [hub,chain,roll])collect(m,x,y,dt);
      }
    }
  }else throw Error('Unknown energy split');
}else if(o.set==='train'){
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

function observe({x,y,yaw,pitch,t,speed,lateral_speed,gyro_z,status,rail,jumpPhase,energy}){
  return {x,y,yaw,pitch,t,speed,lateral_speed,gyro_z,status,rail,jumpPhase,energy};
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
  let p=await sim.send({reset:true,challenge,surfaceMu:task.mu,motorParameters,domain:task.domain}),r=observe(p);
  const boxes=p.boxes.filter(b=>b.kind!=='temporary');
  const planner=makePlanner(boxes,floorBounds(p),p.surfaces);
  const n=new PointNavigator(planner,method);
  n.links=boxes.filter(b=>b.kind==='hurdle');n.preference=preference;
  n.periodMs=dt;n.costMode=choice?'collect':(task.mode??o.mode);n.serviceStops=task.stops??Number(o.stops??0);
  if(choice&&task.profile)n.forcedProfile=task.profile;
  if(choice)n.routeChoice=routes=>routes.find(q=>key(q)===choice);
  assert.ok(n.select(r,{x,y}),JSON.stringify(task));
  const trip=n.trip,plan=trip.selected,decision=key(plan);
  if(choice)assert.equal(decision,choice);
  const routes=trip.routes??[trip.ground,trip.alternative].filter(Boolean);
  const replay=o.trace?{base:{course:'nav_hub',boxes:p.boxes,surfaces:p.surfaces,profile:p.profile,width:p.width,route:plan.path},frames:[]}:null;
  let dist=0,peak=0,air=false,turn=0,starts=0,moving=false;
  const phases={},initialYaw=r.yaw*Math.PI/180;
  let prefix=null;
  while(n.active&&r.t<95){
    const cmd=n.step(r);
    const wait=r.t<trip.service.until;
    if(replay){
      if(trip.selected!==plan&&!replay.change)replay.change={t:r.t,path:n.path};
      replay.frames.push({...r,poses:p.poses,movers:p.movers,roll:p.roll,z:p.z,work:p.workJ,phase:trip.phase,airborne:p.airborne,bottom:p.bottom});
    }
    if(!n.active)break;
    const before=p.energy;
    p=await sim.send({challenge,...cmd});
    const next=observe(p);
    if(p.energy){
      const v=Math.hypot(next.speed,next.lateral_speed);
      if(v>.30&&!moving){starts++;moving=true}
      if(v<.08)moving=false;
      turn+=Math.abs(next.gyro_z)*(next.t-r.t);
      // Exclusive measured phase totals are diagnostics, never planner inputs.
      const phase=wait?'dwell':!['drive','detour'].includes(trip.phase)?'cross':
        Math.abs(next.gyro_z)>.18?'turn':v<.30||Math.abs(v-r.speed)>.8*(next.t-r.t)?'transient':'cruise';
      const f=phases[phase]??={seconds:0,electricJ:0,slipM:0,slipJ:0};
      f.seconds+=next.t-r.t;
      for(const k of ['electricJ','slipM','slipJ'])f[k]+=p.energy[k]-before[k];
    }
    dist+=Math.hypot(next.x-r.x,next.y-r.y);
    if(!prefix&&dist>=2&&p.energy){
      prefix={distance:dist,slipM:p.energy.slipM,seconds:next.t,electricJ:p.energy.electricJ};
      if(o.set==='energyProbe'){
        console.log(JSON.stringify({...task,prefix,heading:Math.atan2(plan.path[1].y-plan.path[0].y,plan.path[1].x-plan.path[0].x)-initialYaw}));
        return;
      }
    }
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
  if(p.energy){
    assert.ok(Math.abs(p.energy.positiveJ-p.workJ)<1e-4);
    Object.assign(row,{energy:p.energy,turn,starts,holds:trip.service.count,phases,prefix,feedback:trip.feedback,motorParameters});
  }
  if(o.set.startsWith('energy')){
    assert.ok(p.energy&&'idleJ' in p.energy);
    Object.assign(row,{legs:[...plan.edges.map(e=>e.approach),plan.tail],yaw0:initialYaw,
      directions:plan.edges.map(e=>e.yaw)});
  }
  if(task.domain){
    const meters=await sim.send({meterEnd:true});
    if(!o.trace){
      const {name,map,x,y,dt,choice,profile,stops}=task;
      console.log(JSON.stringify({name,map,x,y,dt,choice,profile,stops,
        success,completed:row.completed,veto,actual,state:n.state,seconds:row.seconds,
        distance:row.distance,work:row.joules,pitch:row.pitch,holds:row.holds,features:energyFeatures(plan,dt,stops),
        meters:meters.map(m=>[m.batteryJ,m.peakW,m.peak100W,m.busJ,m.overloadJ].map(round))}));
      return;
    }
    row.meters=meters;
    row.profile=plan.profile??0;
    Object.assign(row,{batteryJ:p.energy.batteryJ,peakW:p.energy.peakW});
  }
  console.log(JSON.stringify(replay?{...row,...replay}:row));
  if(o.strict){
    assert.equal(trip.service.count,n.serviceStops);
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
