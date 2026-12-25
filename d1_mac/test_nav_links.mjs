// node d1_mac/test_nav_links.mjs SITE [--native] [--strict] [--dt=60]
import assert from 'node:assert/strict';
import {parseArgs} from 'node:util';
import {native,wasm} from './nav_test_bridge.mjs';
import {makePlanner,floorBounds} from './nav_planner.js';
import {PointNavigator} from './nav_control.js';
const {values:o,positionals}=parseArgs({allowPositionals:true,options:{
  native:{type:'boolean'},trace:{type:'boolean'},verbose:{type:'boolean'},strict:{type:'boolean'},only:{type:'string'},dt:{type:'string',default:'60'}}});
const dt=Number(o.dt),engine=o.native?'native':'wasm';
assert.ok([20,40,60,80].includes(dt)&&(!o.trace||o.native),'Use --native for pose capture and 20–80 ms control periods.');
const sim=o.native?await native(dt,o.trace):await wasm(dt,positionals[0]);
const trials=[
 ['hub','linkHub','balanced','jump'],['eco','linkHub','eco',''],
 ['tight','linkRisk','balanced',''],['fast','linkRisk','fast','jump'],
 ['block','linkBlock','balanced',''],['ground','linkHub','ground',''],
 ['near','linkHub','balanced','',9,-8],
 ['chain','linkChain','balanced','step+jump'],['roll','linkRoll','balanced','roll+jump'],
 ['chainGround','linkChain','ground',''],
];
const round=x=>+x.toFixed(4);
const stats=r=>r&&[r.length,r.seconds,r.joules,r.risk,r.score].map(round);
function observe({x,y,yaw,pitch,t,speed,lateral_speed,gyro_z,status,rail,jumpPhase}){
  return {x,y,yaw,pitch,t,speed,lateral_speed,gyro_z,status,rail,jumpPhase};
}
async function run([name,challenge,preference,expected,x=15.5,y=-8]){
  let p=await sim.send({reset:true,challenge}),r=observe(p);
  const boxes=p.boxes.filter(b=>b.kind!=='temporary');
  const planner=makePlanner(boxes,floorBounds(p),p.surfaces);
  const n=new PointNavigator(planner);
  n.links=boxes.filter(b=>b.kind==='hurdle');
  n.preference=preference;
  n.costMode='legacy'; // reference planner from 403d2af
  assert.ok(n.select(r,{x,y}));
  const trip=n.trip,plan=trip.selected;
  const replay=o.trace?{base:{course:'nav_hub',boxes:p.boxes,surfaces:p.surfaces,
    profile:p.profile,width:p.width,route:plan.path},frames:[]}:null;
  const initial={ground:stats(trip.ground),via:stats(trip.alternative),decision:plan.edges.map(e=>e.action).join('+')};
  let prev='',dist=0,peak=0,air=false;
  while(n.active&&r.t<98){
    const cmd=n.step(r);
    if(replay){
      if(trip.selected!==plan&&!replay.change)replay.change={t:r.t,path:n.path};
      replay.frames.push({...r,poses:p.poses,movers:p.movers,roll:p.roll,z:p.z,work:p.workJ,
        phase:trip.phase,airborne:p.airborne,bottom:p.bottom});
    }
    const id=trip.phase+'/'+r.jumpPhase;
    if(o.verbose&&(prev!==id||Math.round(1000*r.t)%1500===0))
      console.error(name,id,[r.t,r.x,r.y,r.yaw,r.speed,r.gyro_z,p.workJ].map(round),cmd.skill,prev!==id?r.rail:'');
    prev=id;
    if(!n.active)break;
    p=await sim.send({challenge,...cmd});
    const next=observe(p);
    dist+=Math.hypot(next.x-r.x,next.y-r.y);
    r=next;air||=p.airborne&&p.jumpPhase==='tuck';
    peak=Math.max(peak,Math.abs(p.pitch));
  }
  const error=Math.hypot(r.x-x,r.y-y);
  const success=n.state==='arrived'&&error<.15&&Math.hypot(r.speed,r.lateral_speed)<.045;
  const actual=trip.history.filter(e=>e.type==='clear').map(e=>e.action).join('+');
  const veto=trip.history.find(e=>e.type==='veto')?.reason;
  const row={name,engine,dt,challenge,preference,x,y,...initial,actual,veto,success,state:n.state,
    seconds:round(r.t),distance:round(dist),joules:round(p.workJ),pitch:round(peak),error:round(error),
    air,events:trip.history.map(e=>[e.type,e.action,e.reason,...[e.t,e.x,e.y].map(round)])};
  console.log(JSON.stringify(replay?{...row,...replay}:row));
  if(o.strict){
    assert.ok(success,name);
    assert.equal(actual,expected,name);
    assert.equal(air,expected.includes('jump'),name);
    assert.equal(veto,name==='block'?'landing':undefined,name);
  }
}
try{for(const t of trials)if(!o.only||o.only.split(',').includes(t[0]))await run(t)}
finally{await sim.close()}
