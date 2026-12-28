// node d1_mac/test_nav_cross.mjs SITE [--native] [--sense] [--set=train|demo|eval|mix|manual|paired] [--trace]
import {parseArgs} from 'node:util';
import {readFileSync} from 'node:fs';
import {native,wasm,odometry} from './nav_test_bridge.mjs';
import {PointNavigator} from './nav_control.js';
import {makePlanner,floorBounds} from './nav_planner.js';
import {crossingPlan} from './nav_cross.js';
import assert from 'node:assert/strict';
const {values:opt,positionals}=parseArgs({allowPositionals:true,options:{
  native:{type:'boolean'},sense:{type:'boolean'},trace:{type:'boolean'},set:{type:'string',default:'demo'},
  shard:{type:'string',default:'0/1'},dt:{type:'string',default:'60'},pace:{type:'string'},
  previous:{type:'boolean'},powerBaseline:{type:'boolean'},recoveryBaseline:{type:'boolean'},strict:{type:'boolean'}}});
const stress=opt.set==='stress'?JSON.parse(readFileSync(new URL('./results/nav_p0/regression_stress.json',import.meta.url))).points:null;
const varied=opt.set==='varied'?JSON.parse(readFileSync(0,'utf8')):null;
if(varied)assert.ok(opt.native);
if(stress)assert.ok(opt.native,'Stress requires a native model copy');
const engine=opt.native?'native':'wasm',dt=Number(opt.dt),[id,count]=opt.shard.split('/').map(Number);
assert.ok([opt.previous,opt.powerBaseline,opt.recoveryBaseline,opt.sense].filter(Boolean).length<=1);
assert.ok(!opt.sense||!['train','manual','paired'].includes(opt.set),'Sense will not take a forced action');
const baseline=opt.recoveryBaseline?'recovery':opt.powerBaseline?'power':opt.previous;
const sim=await (opt.native?native(dt,false,baseline,opt.sense):wasm(dt,positionals[0],baseline,opt.sense));
const options=['roll','step','jump','detour'],goal={x:4.8,y:0};
const demo=['leapLow','leapStep','leap','leapLong','leapBlock','leapTall'];
const list=(n,prefix)=>Array.from({length:n},(_,i)=>prefix+i);
const cases={demo,stress:Array((stress?.length??0)*3).fill('leap'),varied:varied?.map(x=>x.challenge),
  power:['leapPrevious','leap'],train:list(72,'leapTrain'),paired:list(24,'leapEval'),eval:list(24,'leapEval'),
  mix:list(20,'leapMix'),manual:['leap']}[opt.set];
const round=x=>+x.toFixed(5);
function observe({x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose,jumpPhase,rail}){
  return {x,y,t,yaw,pitch,speed,lateral_speed,gyro_z,status,navDepth,navDepthTime,navDepthPose,jumpPhase,rail};
}
async function run(challenge,i,force){
  const domain=stress?.[Math.floor(i/3)].domain??varied?.[i].domain;
  let p=await sim.send({challenge,reset:true,domain}),r=odometry(p,observe(p),opt.sense);
  const boxes=crossingPlan(p.boxes,r);
  const planner=makePlanner(boxes,floorBounds(p),p.surfaces);
  const nav=new PointNavigator(planner,'astar','ppo');
  const pace=stress?[.32,.55,.8][i%3]:Number(varied?.[i].pace??opt.pace??
    (['demo','manual','power'].includes(opt.set)?.55:.32+((i*23+9)%49)/100));
  assert.ok(nav.select(r,goal,false,{speed:pace,decide:force?()=>force:undefined}));
  const cross=nav.crossing;
  let pitch=0,air=false,peak=0,low=2,stuck=0,energy=0,prevSpeed=0,shock=0;
  const trace=[];
  while(nav.active&&r.t<22){
    const cmd=nav.step(r);
    // Keep the approach and goal tracking. Do not tell Sense which skill
    // the old point planner chose, even for the 11 cm test cases.
    if(opt.sense){
      delete cmd.skill;
      delete cmd.jump;
    }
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
    r=odometry(p,observe(p),opt.sense);
  }
  const state=['collision','fallen'].includes(p.status)?p.status:nav.active?'stalled':nav.state;
  const error=Math.hypot(p.x-goal.x,p.y-goal.y);
  const success=state==='arrived'&&error<.15&&Math.hypot(p.speed,p.lateral_speed)<.045;
  const row={engine,challenge,dt,pace,forced:force,obs:cross?.obs,raw:cross?.raw,action:cross?.action,
    success,state,seconds:round(p.t),error:round(error),pitch:round(pitch),peak:round(peak),
    minSpeed:low<2?round(low):null,variation:round(energy),shock:round(shock),
    previous:!!opt.previous,powerBaseline:!!opt.powerBaseline,recoveryBaseline:!!opt.recoveryBaseline,
    domain,phase:p.jumpPhase,energy:p.energy,landing:p.landing,
    air:!!air,wheelContact:p.wheelContact,trigger:p.trigger,...(opt.trace?{trace,path:nav.path}:{})};
  if(opt.sense)Object.assign(row,{senseCounts:p.senseCounts,poseError:Math.hypot(p.x-r.x,p.y-r.y),
                                 executed:p.skill??null});
  console.log(JSON.stringify(row));
  if(opt.strict){
    assert.ok(success&&cross?.raw===cross?.action);
    if(opt.sense)assert.equal(row.executed,cross.action);
    if(['eval','power'].includes(opt.set))assert.ok(air&&cross.action==='jump'&&!p.wheelContact);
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
