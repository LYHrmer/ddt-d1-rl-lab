// Record the same 0.50 m/s nominal stairs as test_power_regression.collect_navigator.
// node d1_mac/grip_replay.mjs SITE OUTPUT_DIRECTORY [--adaptive | --wide [GROUP:INDEX ...] | --joint | --joint-extra GROUP:INDEX ...]
// With --adaptive, pair every missed continuous-speed trial from e3f47f0
// with its newly simulated counterpart, then compare a full 0.50 m/s climb.
// Store the 23 actual WASM joint coordinates. The offline viewer instantiates
// the OEM geometry with drive_server.poses, without advancing native physics.
import assert from 'node:assert/strict';
import {existsSync,readFileSync,mkdirSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit} from './test_drive_contacts.mjs';

// --joint includes all 14 braking failures. --joint-extra GROUP:ID ... selects
// separate paired tests. --joint-previous audits d90ff48 before training.
const [dir,out,mode,...extra]=process.argv.slice(2);
const joint=['--joint','--joint-extra','--joint-previous'].includes(mode);
const wide=joint||mode==='--wide',adaptive=wide||mode==='--adaptive';
assert.ok(wide||(!extra.length&&(!mode||adaptive)),'Expected [--adaptive | --wide [GROUP:INDEX ...]]');
const local=file=>import(pathToFileURL(resolve(dir,file)).href);
const {loadMuJoCo,makeXML,Physics,EnergyMeter}=await local('drive_wasm.js');
const {Navigator}=await local('drive_adapter.js');
const {applyRoad}=await local('grip_online.js');
const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
delete params.gripReserve;
if(!joint)delete params.gripJoint;
if(!wide)delete params.gripWide;
const M=await loadMuJoCo('./mujoco'),xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const route=params.courses.find(c=>c.id==='stairs_80');
const {profile,width,goal}=route;
const edges=profile.flatMap(([x,top],i)=>{
  const prev=profile[i-1];
  return prev&&prev[0]===x&&top>prev[1]?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
});
assert.equal(edges.length,4);
const enter=edges[0].x-.5, exit=edges.at(-1).x+.6;

function record(weights,{speed:command=.5,end=command,mu=null,low=.38,high=.72,offset=0,start=3,duration=1.3}={}){
  const wrapped=Object.create(M),force=new M.DoubleBuffer(6);
  const nav=new Navigator(weights),sim=new Physics(wrapped,makeXML(xml,route));
  try {
    let request=Array(6).fill(0);
    if(joint){
      const step=nav.grip.step.bind(nav.grip);
      nav.grip.step=(...args)=>{
        const result=step(...args);
        request=Array.from(result);
        return result;
      };
    }
    const {events,track,setDelta}=audit(M,sim,edges,force);
    wrapped.mj_step=(m,d)=>{
      M.mj_step(m,d);
      const u=sim.applied;
      assert.equal(u[2],u[6]);
      assert.equal(u[10],u[14]);
      setDelta([0,.4*u[2],0,0,.4*u[10],0]);
      track(m,d);
    };
    for(let i=0;i<10;i++)nav.step(sim);
    if(typeof mu==='number'){
      for(let i=0;i<sim.m.ngeom;i++){
        if(sim.m.geom_bodyid[i]===0||sim.wheels.includes(i))sim.m.geom_friction[3*i]=mu;
      }
    }
    sim.workJ=0;
    sim.energy=new EnergyMeter(sim);
    const frames=[];
    function pose(setpoint=command){
      const rad=180/Math.PI, qpos=Array.from(sim.d.qpos),[x,y,z]=qpos;
      frames.push({qpos,t:frames.length*.02,x,y,z,pitch:sim.pitch*rad,roll:sim.roll*rad,
        yaw:sim.yaw*rad,speed:sim.speed,force:sim.wheelFeedback().force,energy:sim.energy.snapshot(),
        risk:nav.grip.risk,confidence:nav.grip.confidence,frontShare:nav.grip.frontShare,
        lifts:events.filter(row=>row.every(e=>e.active&&e.crossed)).length});
      if(adaptive){
        const f=frames.at(-1);
        f.upwardNs=events.flat().reduce((n,e)=>n+e.upward,0);
        f.crossings=events.flat().filter(e=>e.crossed).length;
        if(nav.grip.uncertainty!=null)f.uncertainty=nav.grip.uncertainty;
        if(wide){
          f.setpoint=setpoint;
          f.frontNs=events.reduce((n,row)=>n+row[0].upward+row[1].upward,0);
          f.stepNs=events.map(row=>row.reduce((n,e)=>n+e.upward,0));
          f.stepStates=events.map(row=>!row.every(e=>e.crossed)?0:row.every(e=>e.active)?2:1);
          if(nav.grip.gain!=null)f.switchGain=nav.grip.gain;
          if(joint){
            f.request=request;
            if(nav.grip.phase!=null)f.leadMM=1000*nav.grip.phase;
          }
        }
      }
    }
    pose();
    Object.assign(frames[0],{course:route.id,profile,width,goal,boxes:[]});
    let entry=null,finish=null,status='timeout';
    const limit=adaptive?2250:Math.ceil((exit/command+3)*50);
    for(let i=0;i<limit;i++){
      if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
      const speed=command+(end-command)*Math.min(1,Math.max(0,(i*.02-start)/duration));
      const x=sim.d.qpos[0],s=nav.step(sim,{speed});
      pose(speed);
      const at=p=>s.time-.02*(s.x-p)/(s.x-x);
      if(entry===null&&s.x>=enter)entry=at(enter);
      if(finish===null&&s.x>=exit)finish=at(exit);
      if(Math.cos(s.pitch)*Math.cos(s.roll)<Math.cos(.9)){status='fallen';break}
      if(s.x<-2.4||Math.abs(sim.d.qpos[1])>route.width/2-.32){status='boundary';break}
      if(s.x>=exit+(adaptive ? .10 : 0)){status='finish';break}
    }
    frames.at(-1).status=status;
    const success=status==='finish'&&events.flat().every(e=>e.crossed)&&(!adaptive||
      sim.wheels.every(w=>sim.d.geom_xpos[3*w]-sim.m.geom_size[3*w]>=edges.at(-1).x&&
        sim.d.geom_xpos[3*w+2]>edges.at(-1).top));
    const stages=events.map(row=>row.every(e=>e.active&&e.crossed));
    const actual=success?(exit-enter)/(finish-entry):null;
    const domain=typeof mu==='string'?{mode:mu,mu:high,low,offset}:mu===null?{}:{mu};
    if(end!==command)Object.assign(domain,{end,rampStart:start,rampEnd:start+duration});
    const index=end<command?'网页减速':end>command?'网页加速':mu==='smooth'?'网页渐滑':mu==='patch'?'网页湿滑':mu===null?'网页标称':'网页低附着';
    return {engine:'wasm',domain,command,index,success,actual,stages,frames};
  } finally {sim.dispose();force.delete()}
}

mkdirSync(out,{recursive:true});
assert.ok(params.gripLoad?.loadControl.some(Boolean),'Build the site with trained web parameters first');
if(joint){
  const read=name=>JSON.parse(readFileSync(new URL('./results/'+name+'.json',import.meta.url)));
  const archive={braking:read('grip_wide_web/paired').braking.rows,
    confirm:read('grip_wide_web/confirmation').rows};
  const file=new URL('./results/grip_joint_web/paired.json',import.meta.url);
  const tests=mode==='--joint-previous'&&!existsSync(file)?null:read('grip_joint_web/paired');
  const failed=Object.entries(archive).flatMap(([group,rows])=>
    rows.flatMap((r,i)=>r.wide.passed?[]:[group+':'+i]));
  assert.equal(failed.length,14);
  const cases=mode==='--joint-extra'?extra:failed;
  assert.ok(cases.length&&new Set(cases).size===cases.length);
  if(mode!=='--joint-extra')assert.equal(extra.length,0);
  const versions=[['old',{...params,gripJoint:undefined}]];
  if(mode!=='--joint-previous'){
    assert.ok(params.gripJoint,'Please build the joint policy first');
    versions.push(['new',params]);
  }
  for(const [name,weights] of versions){
    const traces=cases.map(code=>{
      assert.match(code,/^\w+:\d+$/);
      const [group,i]=code.split(':');
      const published=tests?.[group]?.rows[i];
      const c=archive[group]?.[i]??published;
      assert.ok(c&&(!c.route||c.route===route.id));
      if(tests){
        assert.ok(published,'No match for '+code);
        for(const k of ['speed','end','mu','low','high','offset','start','duration'])
          assert.equal(c[k],published[k],code+' '+k);
      }
      const data=record(weights,c);
      data.index=code.replace(':','');
      const r=name==='old'?published?.wide??c.wide:published?.joint;
      if(tests)assert.ok(r,'Missing paired evaluation for '+code);
      const last=data.frames.at(-1);
      const peak=Math.max(...data.frames.map(f=>Math.abs(f.pitch)));
      if(r){
        assert.deepEqual([data.success,last.status,data.frames.length,last.lifts],
          [r.passed,r.state,r.ticks+1,r.active],code);
        assert.ok(Math.abs(peak-r.peak)<.0001&&Math.abs(last.upwardNs-r.upwardNs)<.0001,code);
        const active=last.stepNs.reduce((s,v,j)=>s+(data.stages[j]?v:0),0);
        assert.ok(Math.abs(active-r.activeNs)<.0001,code);
        if(r.stages){
          assert.deepEqual(data.stages,r.stages.map(s=>s.active),code);
          assert.ok(r.stages.every((s,j)=>Math.abs(s.upwardNs-last.stepNs[j])<.0001),code);
        }
      }
      console.log(name,code,c.mu,c.speed,last.status,last.lifts,peak,last.upwardNs);
      return JSON.stringify(data);
    });
    writeFileSync(resolve(out,name+'.json'),traces.join('\n')+'\n');
  }
}else if(wide){
  const base=JSON.parse(readFileSync(new URL('./results/grip_adaptive_web/paired.json',import.meta.url)));
  const file=new URL('./results/grip_wide_web/paired.json',import.meta.url);
  const tested=existsSync(file)?JSON.parse(readFileSync(file)):null;
  const failed=base.changes.rows.filter(r=>!r.adaptive.passed);
  assert.equal(failed.length,1);
  const cases=[failed[0],base.surface.rows.find(r=>r.speed===.50&&r.mu==null)];
  const same=(a,b)=>['speed','end','mu','low','high','offset','start','duration'].every(k=>a[k]===b[k]);
  const reports=cases.map((c,i)=>tested?.[i?'surface':'changes'].rows.find(r=>same(r,c)));
  for(const selection of extra){
    assert.match(selection,/^\w+:\d+$/);
    const [name,id]=selection.split(':');
    const c=tested[name].rows[Number(id)];
    assert.ok(!c.route||c.route===route.id);
    assert.ok(!cases.some(r=>same(r,c)));
    cases.push(c);
    reports.push(c);
  }
  assert.ok(params.gripWide,'Build the site with the wide-speed policy first');
  for(const [name,weights] of [['old',{...params,gripWide:undefined}],['new',params]]){
    const traces=cases.map((c,i)=>{
      const data=record(weights,c);
      const final=data.frames.at(-1),peak=Math.max(...data.frames.map(f=>Math.abs(f.pitch)));
      const r=name==='old'?c.adaptive:reports[i]?.wide;
      if(name==='new')assert.ok(data.frames.every(f=>Number.isFinite(f.switchGain)));
      if(tested||name==='old')assert.ok(r,'Missing paired validation '+name+' '+i);
      if(r){
        assert.equal(data.success,r.passed);
        assert.equal(final.status,r.state);
        assert.equal(data.frames.length,r.ticks+1);
        assert.equal(final.lifts,r.active);
        assert.ok(Math.abs(peak-r.peak)<.0001);
        assert.ok(Math.abs(final.upwardNs-r.upwardNs)<.0001);
      }
      console.log(name,c.mu,c.speed,final.status,final.lifts,peak,final.upwardNs);
      return JSON.stringify(data);
    });
    writeFileSync(resolve(out,name+'.json'),traces.join('\n')+'\n');
  }
}else if(adaptive){
  const ref=JSON.parse(readFileSync(new URL('./results/grip_web/paired.json',import.meta.url)));
  const cases=[...ref.shifted.rows,...ref.holdout.rows].filter(r=>!r.current.passed);
  cases.push(ref.surface.rows.find(r=>r.speed===.5&&r.mu==null));
  assert.equal(cases.length,9);
  const current=JSON.parse(readFileSync(new URL('./results/grip_adaptive_web/paired.json',import.meta.url)));
  const regressions=current.changes.rows.filter(r=>r.load.passed&&!r.adaptive.passed);
  assert.equal(regressions.length,1);
  cases.push(...regressions);
  assert.ok(params.gripAdaptive,'Build the site with the adaptive policy first');
  for(const [name,weights] of [['old',{...params,gripAdaptive:undefined}],['new',params]]){
    const traces=cases.map(c=>{
      const data=record(weights,c);
      const final=data.frames.at(-1),peak=Math.max(...data.frames.map(f=>Math.abs(f.pitch)));
      if(name==='new')assert.ok(data.frames.every(f=>Number.isFinite(f.uncertainty)));
      const r=name==='old'?c.current??c.load:c.adaptive;
      if(r){
        assert.equal(data.success,r.passed);
        assert.equal(final.status,r.state);
        assert.equal(data.frames.length,r.ticks+1);
        assert.equal(final.lifts,r.active);
        assert.ok(Math.abs(peak-r.peak)<.0001);
        assert.ok(Math.abs(final.upwardNs-r.upwardNs)<.0001);
      }
      console.log(name,c.mu,c.speed,final.status,final.lifts,peak,final.upwardNs);
      return JSON.stringify(data);
    });
    writeFileSync(resolve(out,name+'.json'),traces.join('\n')+'\n');
  }
}else for(const [name,weights] of [['old',{...params,gripAdaptive:undefined,gripLoad:undefined}],
                                  ['new',{...params,gripAdaptive:undefined}]]){
  const data=record(weights);
  const {success,actual,stages,frames}=data;
  const pitch=Math.max(...frames.map(f=>Math.abs(f.pitch)));
  console.log(name,{success,actual,stages,pitch});
  if(name==='old'){
    assert.ok(success&&Math.abs(pitch-20.97)<.01);
    assert.equal(stages.filter(Boolean).length,1);
    assert.equal(frames.at(-1).frontShare,undefined);
  }else assert.ok(frames.every(f=>Number.isFinite(f.frontShare)));
  writeFileSync(resolve(out,name+'.json'),JSON.stringify(data)+'\n');
}
