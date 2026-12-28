// Causal load distillation and independent end-to-end browser policy tests.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,appendFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {stairRunner,compare,intervals} from './grip_web_rollout.mjs';
import {features,readSensors} from './grip_sense.js';

const [site,stage,out,part]=process.argv.slice(2);
assert.ok(site&&out&&['collect','rank','freeze','pair','merge','kinematics'].includes(stage));
if(['collect','rank','pair'].includes(stage))assert.ok(['0','1','2'].includes(part));
const prev=JSON.parse(readFileSync(new URL('./results/grip_delta_web/paired.json',import.meta.url)));
const base={effect:true,conditional:true,horizon:true,blend:true,chain:true,delta:true,traction:'region',effective:true};
const setup=({speed,end,start,duration,mu,low,high,offset})=>({speed,end,start,duration,mu,low,high,offset});
const old=prev.rows.slice(0,128);
const hard=prev.rows.filter(c=>!c.delta.passed);
const train=[...old,...hard.filter(c=>!old.includes(c))];
const mine=i=>i%3===Number(part);
const write=(name,obj)=>writeFileSync(resolve(out,name+'.json'),JSON.stringify(obj)+'\n');
const read=name=>JSON.parse(readFileSync(resolve(out,name+'.json')));
function suite(seed,n){
  const u=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)+.5)/4294967296;
  return Array.from({length:n},()=>{
    const low=.36+.06*u(),high=.67+.18*u(),offset=-.19+.38*u();
    const speed=.55+.09*u(),end=.45+.09*u(),start=2.55+1.2*u(),duration=.78+1.12*u();
    return [null,low,'smooth','patch'].map(mu=>({speed,end,start,duration,mu,low,high,offset}));
  }).flat();
}
const valid=suite(810599,7),fresh=suite(2284101,32);
const seen=new Set([...train,...valid,...prev.rows].map(c=>c.speed));
assert.ok(fresh.every(c=>!seen.has(c.speed)));
const candidates=[[1,0],[.97,-.65],[1.03,0],[1,-1.5],[.985,.65],[1.02,-.75]];
const score=r=>Number(r.passed)*1000+r.active*2-r.upwardNs*.1-r.peak*.1;
const sum=arr=>arr.reduce((a,b)=>a+b,0);
if(stage==='kinematics'){
  // Reconstruct Jacobians from the sensor packet on a separate, inert model
  // at a fixed position. No world pose, contact data or linear velocity.
  const report={ticks:0,peakAxleDiff:0,peakOdomDiff:0};
  function inspect(nav,sim){
    const {M,m}=sim;
    const d=new M.MjData(m),estimate=sim.estimate.bind(sim),dispose=sim.dispose.bind(sim);
    sim.dispose=()=>{d.delete();dispose()};
    let v=0;
    sim.estimate=()=>{
      estimate();
      const s=readSensors(sim);
      assert.deepEqual([s.q.length,s.dq.length,s.current.length],[16,16,16]);
      d.qpos.set([0,0,.5,...sim.d.qpos.subarray(3,7),...s.q]);
      d.qvel.set(s.gyro,3);
      d.qvel.set(s.dq,6);
      M.mj_kinematics(m,d);
      M.mj_comPos(m,d);
      const c=Math.cos(sim.yaw),sn=Math.sin(sim.yaw);
      const wheel=sim.wheels.map(i=>{
        const body=m.geom_bodyid[i],rim=d.xpos.slice(3*body,3*body+3);
        assert.ok(!m.geom_pos.subarray(3*i,3*i+3).some(Boolean));
        rim[2]-=.087;
        M.mj_jac(m,d,sim.jac,null,rim,body);
        const J=sim.jac.GetView();
        let speed=0;
        for(let j=3;j<22;j++)speed-=(c*J[j]+sn*J[j+m.nv])*d.qvel[j];
        return speed;
      });
      const axle=[(wheel[0]+wheel[1])/2,(wheel[2]+wheel[3])/2];
      report.peakAxleDiff=Math.max(report.peakAxleDiff,...axle.map((x,i)=>Math.abs(x-sim.axleV[i])));
      wheel.sort((x,y)=>x-y);
      v+=Math.max(-.11,Math.min(.11,(wheel[1]+wheel[2])/2-v));
      report.peakOdomDiff=Math.max(report.peakOdomDiff,Math.abs(v-sim.v));
      report.ticks++;
    };
    sim.wheelFeedback=()=>{throw Error('Privileged feedback')};
  }
  const {run,params}=await stairRunner(site,'pair',{...base,sense:true,inspect});
  const test=read('paired');
  for(const c of [...test.rows.slice(0,8),...test.history]){
    const r=run(c,params.gripDelta);
    assert.deepEqual(r,c.sense);
  }
  assert.ok(report.peakAxleDiff<1e-9&&report.peakOdomDiff<1e-9);
  write('kinematics',report);
  console.log(report);
}
if(stage==='pair'){
  const deltaRunner=await stairRunner(site,'pair',base);
  let diagnostics;
  const senseRunner=await stairRunner(site,'pair',{...base,sense:true,inspect(nav,sim){
    const truth=sim.wheelFeedback.bind(sim),predict=nav.sense.update.bind(nav.sense);
    // No privileged fallback. Compute independent audit data after inference.
    sim.wheelFeedback=()=>{throw Error('Privileged feedback')};
    diagnostics={n:0,error:0,sq:0,misclassified:0,hubMax:0};
    nav.sense.update=packet=>{
      predict(packet);
      if(sim.tick<10)return;
      const y=truth();
      for(let i=0;i<4;i++){
        const f=nav.sense.force[i],e=Math.abs(y.force[i]-f);
        diagnostics.error+=e;
        diagnostics.sq+=e*e;
        diagnostics.misclassified+=Number((f>18)!==(y.force[i]>18));
        diagnostics.hubMax=Math.max(diagnostics.hubMax,Math.abs(y.height[i]-nav.sense.height[i]));
        diagnostics.n++;
      }
      diagnostics.counts=nav.sense.counts;
    };
  }});
  assert.deepEqual(senseRunner.params.gripSense,read('policy'));
  const rows=[];
  for(const [i,c] of [...fresh,...hard.map(setup)].entries())if(mine(i)){
    const delta=deltaRunner.run(c,deltaRunner.params.gripDelta);
    const sense=senseRunner.run(c,senseRunner.params.gripDelta);
    console.log(i,delta.state,sense.state,sense.active,diagnostics.hubMax);
    assert.ok(diagnostics.hubMax<1e-6);
    assert.ok(diagnostics.counts.stairs>0);
    rows.push({i,...c,delta,sense,diagnostics});
  }
  write('pair'+part,rows);
}
if(stage==='merge'){
  const all=[0,1,2].flatMap(i=>read('pair'+i)).sort((a,b)=>a.i-b.i);
  assert.deepEqual(all.map(setup),[...fresh,...hard.map(setup)]);
  const rows=all.slice(0,fresh.length),history=all.slice(fresh.length);
  const totals=name=>sum(rows.map(r=>r.diagnostics[name]));
  const n=totals('n');
  const sensor={n,mae:totals('error')/n,rmse:Math.sqrt(totals('sq')/n),
    accuracy18:1-totals('misclassified')/n,hubMax:Math.max(...rows.map(r=>r.diagnostics.hubMax))};
  const stats=a=>compare(a,['delta','sense']);
  const groups=['normal','low','smooth','patch'].map((group,j)=>({group,
    ...stats(rows.filter(r=>r.i%4===j))}));
  const ci=intervals(rows,'delta','sense');
  const summary=stats(rows);
  write('paired',{sensor,groups,ci,summary,rows,history});
  console.log({sensor,ci,summary});
}
if(stage==='rank'){
  const weights=read('policy'),trials=[...valid,...hard].map(setup);
  const configs=[];
  for(const [i,[scale,shift]] of candidates.entries())if(mine(i)){
    const sense={...weights,scale,shift};
    const {run,params}=await stairRunner(site,'pair',{...base,sense});
    const rows=trials.map((c,j)=>{
      const r=run(c,params.gripDelta);
      console.log(i,j,r.state,r.active);
      return {passed:r.passed,score:score(r)};
    });
    configs.push({i,scale,shift,passed:rows.filter(r=>r.passed).length,
        hardPassed:rows.slice(valid.length).filter(r=>r.passed).length,
        score:rows.reduce((s,r)=>s+r.score,0),rows});
  }
  write('rank'+part,configs);
}
if(stage==='freeze'){
  const configs=[0,1,2].flatMap(i=>read('rank'+i)).sort((a,b)=>b.score-a.score);
  const {i,scale,shift}=configs[0];
  console.log(configs.map(({rows,...r})=>r));
  write('selection',{valid,hard:hard.map(setup),configs,selected:i});
  write('policy',{...read('policy'),scale,shift});
}
if(stage==='collect'){
  const path=resolve(out,'sensors'+part+'.f32');
  writeFileSync(path,'');
  let rows=[];
  function inspect(nav,sim){
    const step=sim.M.mj_step;
    let previous,n=0;
    sim.M.mj_step=(m,d)=>{
      if(++n%10===0)previous=readSensors(sim);
      step(m,d);
    };
    const oracle=sim.wheelFeedback.bind(sim);
    sim.wheelFeedback=()=>{
      const y=oracle(),s=readSensors(sim);
      for(let i=0;i<4;i++)rows.push(...features(s,previous,i),y.force[i]);
      return y;
    };
  }
  const {run,params}=await stairRunner(site,'pair',{...base,inspect});
  for(const [j,c] of train.entries())if(mine(j)){
    rows=[];
    const r=run(c,params.gripDelta);
    assert.equal(r.state,c.delta.state);
    assert.equal(rows.length%29,0);
    appendFileSync(path,Buffer.from(new Float32Array(rows).buffer));
    console.log(j,r.state,rows.length/29,new Date());
  }
  const {loadMuJoCo,Physics,makeXML}=await import(resolve(site,'drive_wasm.js'));
  const {Navigator}=await import(resolve(site,'drive_adapter.js'));
  const M=await loadMuJoCo('./mujoco'),xml=readFileSync('.d1-mjcf/robot.xml','utf8');
  const routes=['stairs_50','stairs_60','stairs_70','mixed_60','uneven','quad_rocks','quad_bank','quad_split','quad_cross'];
  for(const [j,name] of routes.entries())if(mine(j)){
    for(const v of [.49,.57,.71]){
      rows=[];
      const c=params.courses.find(c=>c.id===name),quad=!!c.pieces;
      const sim=new Physics(Object.create(M),makeXML(xml,c),20,quad?'quad':false);
      const nav=new Navigator({...params,deltaEnabled:true},quad?'flow':false);
      sim.state=()=>null;
      try {
        inspect(nav,sim);
        for(let i=0;i<620&&sim.rot[8]>.66;i++)nav.step(sim,{speed:i>=10?v:0});
      }finally{sim.dispose()}
      appendFileSync(path,Buffer.from(new Float32Array(rows).buffer));
      console.log(name,v,rows.length/29);
    }
  }
}
