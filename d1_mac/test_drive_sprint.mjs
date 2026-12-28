// node d1_mac/test_drive_sprint.mjs SITE [--full-grip [--policy=Effect|Conditional|Horizon|Blend|Chain|Delta]]
// Use actual world vx, not the target or the policy's inertial estimate.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {policy,configure,auditDriver} from './test_sense_driver.mjs';
const dir=resolve(process.argv[2]);
const local=name=>import(pathToFileURL(resolve(dir,name)).href);
const {loadMuJoCo,makeXML,Physics}=await local('drive_wasm.js');
const {Navigator}=await local('drive_adapter.js');
const M=await loadMuJoCo('./mujoco');
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const config=readFileSync(resolve(dir,'controller.json'));
const {courses,...weights}=JSON.parse(config);
// Default flat driving keeps the fixed benchmark. In the extra 5 m/s trial
// retain the full stair policy to check that its residuals stay inactive.
const fullGrip=process.argv.includes('--full-grip');
if(!fullGrip&&policy)Object.assign(weights,configure(weights));
else if(!fullGrip){
  delete weights.gripJoint;delete weights.gripWide;
  delete weights.gripAdaptive;
  delete weights.gripLoad;
}
const route=courses.find(r=>r.id==='flat');
assert.deepEqual(route.profile,[[-3,0],[20,0],[70,0]]);
const sim=new Physics(M,makeXML(xml,route),34,false);
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const peak=a=>Math.max(...a.map(Math.abs));
const vector=readFileSync('d1_mac/results/vector/policy.json');
assert.deepEqual(weights.vector,JSON.parse(vector));
const digest=data=>createHash('sha256').update(data).digest('hex');
const deg=180/Math.PI;
function reset(parameters=weights){
  sim.reset();
  assert.equal(sim.wheelScale,34);
  const nav=new Navigator(parameters,'flat');
  for(let i=0;i<10;i++)nav.step(sim);
  return nav;
}
function measure(sequence,nav=reset()){
  const samples=[],segments=[];
  for(const [speed,seconds] of [...sequence,[0,3]]){
    const start=samples.length;
    for(let i=0;i<50*seconds;i++){
      const s=nav.step(sim,{speed});
      assert.ok(s.x<69.2&&Math.abs(s.y)<route.width/2-.32);
      samples.push(s);
    }
    if(speed)segments.push({target_mps:speed,start_s:start*.02,duration_s:seconds,
      wheel_scale_rad_s:sim.wheelScale,wheel_limit_nm:sim.wheelScale===80?8:4,
      final_1s_mps:mean(samples.slice(-50).map(s=>s.vx))});
  }
  const release=samples.length-151,stop=samples.slice(-150).map(s=>Math.hypot(s.vx,s.vy));
  const last=stop.findLastIndex(v=>v>.05),stopped=peak(stop.slice(-25))<=.05;
  const row={peak_mps:Math.max(...samples.map(s=>s.vx)),release_x_m:samples[release].x,
    brake_m:Math.max(...samples.slice(release).map(s=>s.x))-samples[release].x,
    final_mps:samples.at(-1).vx,settled_s:stopped?(last<0?0:(last+2)*.02):null,stopped,
    max_y_m:peak(samples.map(s=>s.y)),peak_pitch_deg:peak(samples.map(s=>s.pitch))*deg};
  assert.ok(stopped&&row.max_y_m<.10&&row.peak_pitch_deg<5);
  if(sequence.length===1){
    const speed=sequence[0][0];
    const v=samples.slice(250,500).map(s=>s.vx),first=samples.findIndex(s=>s.vx>=.95*speed);
    Object.assign(row,{target_mps:speed,cruise_mps:mean(v),rmse_mps:Math.sqrt(mean(v.map(x=>(x-speed)**2))),
      t95_s:(first+1)*.02});
    assert.equal(sim.wheelScale,speed<=2.2?34:80);
    assert.ok(first>=0&&first<500&&row.rmse_mps<.03);
  } else row.segments=segments;
  if(!fullGrip&&policy)Object.assign(row,auditDriver(nav));
  return row;
}
function changeDirection(vy,yaw_rate){
  const nav=reset(),samples=[];
  let handoff=null,entry=null;
  for(let i=0;i<450;i++){
    const cmd=i<150?{speed:5}:i<300?{speed:5,vy,yaw_rate}:{};
    const v=sim.speed,request=nav.vector.vx;
    const s=nav.step(sim,cmd);
    if(i>=150&&i<300){
      if(nav.vy||nav.yawRate){
        assert.equal(nav.vx,.8);
        if(handoff===null){
          assert.ok(Math.max(Math.abs(v),Math.abs(request))<=1.05);
          handoff=(i-150)*.02;
          entry=Math.hypot(samples.at(-1).vx,samples.at(-1).vy);
        }
      } else assert.equal(nav.vx,0);
    }
    assert.ok(Math.abs(s.y)<route.width/2-.32);
    samples.push(s);
  }
  const speeds=samples.map(s=>Math.hypot(s.vx,s.vy));
  const row={vy,yaw_rate,terminal:null,speed_before_mps:speeds[149],brake_before_turn_s:handoff,
    turn_entry_mps:entry,peak_roll_deg:peak(samples.map(s=>s.roll))*deg,
    peak_pitch_deg:peak(samples.map(s=>s.pitch))*deg,max_y_m:peak(samples.map(s=>s.y)),
    stopped:peak(speeds.slice(-25))<=.05};
  assert.ok(handoff>0&&row.peak_roll_deg<10&&row.stopped);
  return row;
}
function run(){
  if(fullGrip){
    const requested=process.argv.find(arg=>arg.startsWith('--policy='))?.slice(9);
    let selected=weights;
    if(['Conditional','Horizon','Blend','Chain','Delta'].includes(requested)){
      assert.ok(weights['grip'+requested]);
      selected={...weights,[requested.toLowerCase()+'Enabled']:true};
    }
    const subset={...weights};
    // Check each fallback. Older release commands may request a prior head.
    for(const name of ['Effect','Settle','Phase','Margin']){
      const field='grip'+name;
      if(!subset[field])continue;
      assert.equal(new Navigator(subset,'flat').grip?.constructor.name,name);
      if(name===requested)selected={...subset};
      if(name==='Margin')break;
      delete subset[field];
    }
    const nav=reset(selected);
    assert.ok(nav.grip);
    if(requested)assert.equal(nav.grip.constructor.name,requested);
    const record=measure([[5,10]],nav);
    console.log(JSON.stringify({controller_sha256:digest(config),policy:nav.grip.constructor.name,
      sample_hz:50,cruise_s:[5,10],record}));
    return;
  }
  const records=[2.2,2.3,3,4,5].map(v=>measure([[v,10]]));
  const transitions=measure([[2.2,4],[5,4],[3,3],[5,3],[2.2,3]]);
  const direction_changes=[];
  for(const vy of [0,-.25,.25])for(const rate of [0,-.7,.7]){
    if(!vy&&!rate)continue;
    direction_changes.push(changeDirection(vy,rate));
    const nav=reset();
    nav.step(sim,{speed:5,vy,yaw_rate:rate});
    assert.equal(nav.vx,.8);
    assert.equal(sim.wheelScale,34);
  }
  const nav=reset();
  for(let i=0;i<120;i++)nav.step(sim,{speed:2.2});
  const queued=[3,7,11,15].map(j=>sim.last[j]*34);
  nav.step(sim,{speed:6});
  assert.equal(nav.vx,5);
  queued.forEach((x,j)=>assert.ok(Math.abs(sim.applied[4*j+3]*80-x)<1e-12));
  console.log(JSON.stringify({controller_sha256:digest(config),vector_sha256:digest(vector),
    sample_hz:50,drive_s:10,cruise_s:[5,10],brake_s:3,wheel_scale_rad_s:80,wheel_limit_nm:8,
    records,transitions,direction_changes},null,2));
}
try {run()} finally {sim.dispose()}
