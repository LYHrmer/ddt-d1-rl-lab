// node d1_mac/test_jump_step.mjs SITE
// Force the same skills in both engines. Use the real scan, 20 ms FIFO,
// servos and contact solver. Only the scorer can inspect the bar geometry.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const site=resolve(process.argv[2]||'.mac-cache/site');
const moduleURL=f=>pathToFileURL(resolve(site,f)).href;
const {Navigator}=await import(moduleURL('drive_adapter.js'));
const {Physics,loadMuJoCo,makeXML}=await import(moduleURL('drive_wasm.js'));
const M=await loadMuJoCo('./mujoco');
const robot=readFileSync('.d1-mjcf/robot.xml','utf8');
const params=JSON.parse(readFileSync(resolve(site,'controller.json'),'utf8'));
const hub=params.courses.find(x=>x.id==='nav_hub');
const {Crossing}=await import(moduleURL('jump_control.js'));
const rows=execFileSync(process.env.PYTHON||'.venv_mac/bin/python',
  ['-m','d1_mac.test_jump_step','--report'],{encoding:'utf8'}).trim().split('\n').map(JSON.parse);
assert.equal(rows.length,12);
for(const row of rows){
  const {mode,centre,start}=row;
  const [src]=params.navChallenges.nav_hub[mode==='roll'?'leapLow':'leapStep'];
  const obstacle={...src,x:centre};
  const sim=new Physics(M,makeXML(robot,{...hub,boxes:[...hub.boxes,obstacle]}),20,'quad');
  const actor=new Navigator(params,'nav');
  try {
    for(let j=0;j<10;j++)actor.step(sim);
    actor.crossing=new Crossing(params.jumpMotor);
    actor.crossing.capture(sim);
    actor.railGeom=sim.geometry.findIndex(g=>g.name==='barrier_'+hub.boxes.length);
    const {d}=sim,touch=new Set(),lift=Array(4).fill(null),over=Array(4).fill(1);
    const check=sim.checkBarriers.bind(sim);
    let peak=0,air=0,streak=0;
    sim.checkBarriers=()=>{
      check();
      if(d.ncon){
        const ct=d.contact;
        for(let j=0;j<d.ncon;j++){
          const c=ct.get(j);
          if(c.geom1===actor.railGeom)touch.add(c.geom2);
          if(c.geom2===actor.railGeom)touch.add(c.geom1);
          c.delete();
        }
        ct.delete();
      }
      peak=Math.max(peak,Math.abs(sim.pitch)*180/Math.PI);
      streak=d.ncon?0:streak+1;
      air=Math.max(air,streak*.002);
      sim.wheels.forEach((w,i)=>{
        const axis=Math.abs(d.geom_xmat[9*w+8]),[radius,half]=sim.geometry[w].size;
        const dx=d.geom_xpos[3*w]-centre;
        const bottom=d.geom_xpos[3*w+2]-radius*Math.sqrt(Math.max(0,1-axis*axis))-half*axis;
        if(Math.abs(dx)<=.020)over[i]=Math.min(over[i],bottom-2*src.hz);
        if(bottom>.01&&lift[i]===null&&sim.applied[4*i+2]*.4<-.05)lift[i]=-dx-.020;
      });
    };
    for(let t=0;t<360;t++){
      actor.step(sim,{speed:start,skill:t<20?'scan':mode});
      if(['aborted','done'].includes(actor.crossing.phase)||sim.obstacleHit)break;
    }
    assert.equal(row.status,'done');
    assert.ok(!row.body_hit&&Math.abs(d.qpos[0]-row.end_x)<1e-6);
    assert.equal(touch.size,row.wheel_hits);
    assert.ok(Math.abs(peak-row.peak_pitch_deg)<1e-5&&Math.abs(air-row.unsupported_s)<1e-6);
    for(let i=0;i<4;i++){
      assert.ok(Math.abs(over[i]-row.over_m[i])<1e-6);
      if(mode==='step')assert.ok(Math.abs(lift[i]-row.activation_m[i])<1e-6);
    }
    assert.equal(actor.crossing.phase,'done');
    assert.ok(!sim.obstacleHit&&[...touch].every(w=>sim.wheels.includes(w)));
    if(mode==='step')assert.ok(!touch.size&&over.every(h=>h>0&&h<1)&&lift.every(z=>z>0));
    else assert.equal(touch.size,4);
  }finally{sim.dispose()}
}
console.log('PASS: 12 native/WASM roll and step trials, including all four wheel clearances');
