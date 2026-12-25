// node d1_mac/test_nav_cross.mjs SITE [--native] [--set=train|demo|eval|mix|manual|paired] [--trace]
import {parseArgs} from 'node:util';
import {native,wasm} from './nav_test_bridge.mjs';
import {PointNavigator} from './nav_control.js';
import {makePlanner,floorBounds} from './nav_planner.js';
import {crossingPlan} from './nav_cross.js';
import assert from 'node:assert/strict';
const {values:opt,positionals}=parseArgs({allowPositionals:true,options:{
  native:{type:'boolean'},trace:{type:'boolean'},set:{type:'string',default:'demo'},
  shard:{type:'string',default:'0/1'},dt:{type:'string',default:'60'},pace:{type:'string'},
  strict:{type:'boolean'}}});
const engine=opt.native?'native':'wasm',dt=Number(opt.dt),[id,count]=opt.shard.split('/').map(Number);
const sim=await (opt.native?native(dt):wasm(dt,positionals[0]));
const options=['roll','step','jump','detour'],goal={x:4.8,y:0};
const demo=['leapLow','leapStep','leap','leapLong','leapBlock','leapTall'];
const list=(n,prefix)=>Array.from({length:n},(_,i)=>prefix+i);
const cases={demo,train:list(72,'leapTrain'),paired:list(24,'leapEval'),eval:list(24,'leapEval'),mix:list(20,'leapMix'),manual:['leap']}[opt.set];
const round=x=>+x.toFixed(5);
function observe({x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose,jumpPhase,rail}){
  return {x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose,jumpPhase,rail};
}
async function run(challenge,i,force){
  let p=await sim.send({challenge,reset:true}),r=observe(p);
  const boxes=crossingPlan(p.boxes,r);
  const planner=makePlanner(boxes,floorBounds(p),p.surfaces);
  const nav=new PointNavigator(planner,'astar','ppo');
  const pace=Number(opt.pace??(['demo','manual'].includes(opt.set)?.55:.32+((i*23+9)%49)/100));
  assert.ok(nav.select(r,goal,false,{speed:pace,decide:force?()=>force:undefined}));
  const cross=nav.crossing;
  let pitch=0,air=false,peak=0,low=2,stuck=0,energy=0,prevSpeed=0,shock=0;
  const trace=[];
  while(nav.active&&r.t<22){
    const cmd=nav.step(r);
    if(opt.trace)trace.push({...r,cmd});
    pitch=Math.max(pitch,Math.abs(p.pitch));
    peak=Math.max(peak,p.speed);
    air ||= p.airborne&&p.jumpPhase==='tuck';
    energy+=Math.abs(p.speed-prevSpeed);
    if(cross?.action&&p.jumpPhase!=='done'&&p.t>.9)shock=Math.max(shock,Math.abs(p.speed-prevSpeed));
    prevSpeed=p.speed;
    if(['step','roll'].includes(p.jumpPhase)&&p.t>1.45){
      low=Math.min(low,p.speed);
      stuck=p.speed<.1?stuck+dt:0;
    }
    if(!nav.active||stuck>=800)break;
    p=await sim.send({challenge,...cmd});
    r=observe(p);
  }
  const state=['collision','fallen'].includes(p.status)?p.status:nav.active?'stalled':nav.state;
  const error=Math.hypot(p.x-goal.x,p.y-goal.y);
  const success=state==='arrived'&&error<.15&&Math.hypot(p.speed,p.lateral_speed)<.045;
  const row={engine,challenge,dt,pace,forced:force,obs:cross?.obs,raw:cross?.raw,action:cross?.action,
    success,state,seconds:round(p.t),error:round(error),pitch:round(pitch),peak:round(peak),
    minSpeed:low<2?round(low):null,variation:round(energy),shock:round(shock),
    air:!!air,wheelContact:p.wheelContact,trigger:p.trigger,...(opt.trace?{trace,path:nav.path}:{})};
  console.log(JSON.stringify(row));
  if(opt.strict){
    assert.ok(success&&cross?.raw===cross?.action);
    if(opt.set==='eval')assert.ok(air&&cross.action==='jump'&&!p.wheelContact);
    if(opt.set==='demo'||opt.set==='mix'){
      const expected=opt.set==='demo'
        ? ['roll','step','jump','detour','detour','detour'][demo.indexOf(challenge)]
        : ['roll','step','detour','detour','detour'][i%5];
      assert.equal(force,null);
      assert.equal(cross.action,expected,challenge);
      assert.equal(air,expected==='jump',challenge);
      assert.equal(!!p.wheelContact,expected==='roll',challenge);
    }
  }
  return row;
}
try{
  for(const [i,name] of cases.entries()){
    if(i%count!==id)continue;
    if(opt.set==='train'){
      for(const action of options)await run(name,i,action);
    }else await run(name,i,['manual','paired'].includes(opt.set)?'manual':null);
  }
}finally{await sim.close()}
