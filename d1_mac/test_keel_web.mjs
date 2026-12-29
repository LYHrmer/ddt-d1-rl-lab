// node d1_mac/test_keel_web.mjs SITE  (run at repo root)
// Replay only copied 38-channel packets and Z16 scanlines after disposing
// the WASM world, including the ten settling ticks and the brake suffix.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const root=path.resolve(process.argv[2]);
const url=name=>pathToFileURL(path.join(root,name)).href;
const {KeelSession}=await import(url('keel_driver.js'));
const {loadMuJoCo}=await import(url('drive_wasm.js'));
const M=await loadMuJoCo(url('mujoco')+'/');
const robot=fs.readFileSync('.d1-mjcf/robot.xml','utf8');
const {keelTerrain,keelStopTerrain,keel}=JSON.parse(fs.readFileSync(path.join(root,'controller.json'),'utf8'));
for(const name of ['keel_sensor','keel_policy','keel_io','axis_vision','axis_policy','axis_io','axis_sensor','flux_policy']){
  const text=fs.readFileSync(path.join(root,name+'.js'),'utf8');
  assert.doesNotMatch(text,/\b(?:xmat|xpos|qpos|qvel|ncon|mocap_pos|geom_xpos|geom_xmat|contact|mj_[a-zA-Z]+)\b/);
}
const launch=terrain=>new KeelSession(M,robot,terrain,keel,0);
const probe=launch(keelTerrain);
assert.equal(probe.sim.m.nsensordata,38);
const Controller=probe.controller.constructor;
probe.dispose();

for(const mode of ['moving','manual','blocked']){
  const terrain=structuredClone(mode==='blocked'?keelStopTerrain:keelTerrain);
  const log=[];
  const {sample,command}=Controller.prototype;
  Controller.prototype.sample=function(data){
    const copy=data.slice();
    log.push({copy});
    sample.call(this,data);
  };
  Controller.prototype.command=function(read,stop){
    const rows=[];
    const result=command.call(this,request=>{
      const depth=read(request);
      rows.push(depth.slice());
      return depth;
    },stop);
    log.push({stop,rows,result:structuredClone(result)});
    return result;
  };
  const session=launch(terrain);
  let frame,tick=0;
  try{
    do{
      const stop=mode==='manual'&&tick===45;
      frame=session.drive(++tick*20,{speed:stop?0:2.1,side:0,turn:0,stop,paused:false},()=>[],()=>[]);
    }while(frame.status==='driving'&&tick<1000);
  }finally{
    session.dispose();
    Object.assign(Controller.prototype,{sample,command});
  }
  const replay=new Controller(keel);
  let steps=0,scans=0;
  for(const {copy,stop,rows,result} of log){
    if(copy){
      replay.sample(copy);
      copy.fill(NaN);
      continue;
    }
    let i=0;
    const actual=replay.command(({length})=>{
      const depth=rows[i++];
      assert.equal(depth.length,length.length);
      return depth;
    },stop);
    assert.deepEqual(actual,result);
    assert.equal(rows.length,i);
    steps++;
    scans+=i;
  }
  assert.equal(steps,tick);
  assert.equal(replay.est.count,100+tick*10);
  assert.deepEqual(replay.est.travel,frame.axis.travel);
  assert.equal(frame.keel.fixes,replay.est.fixes);
  assert.equal(frame.keel.rolls,replay.est.rolls);
  assert.ok(frame.keel.fixes>0&&frame.keel.rolls>0);
  console.log(mode,frame.status,{...frame.keel,steps,scans,samples:replay.est.count,rest:frame.axis.rest,reason:frame.axis.reason});
  if(mode==='moving'){
    assert.equal(frame.status,'finish');
    assert.deepEqual(frame.orbitActions,['jump','jump','jump']);
    assert.ok(Math.abs(frame.y)<.29&&frame.x>=frame.goal);
  }else{
    assert.equal(frame.status,'veto');
    assert.equal(frame.axis.braking,100);
    assert.ok(frame.axis.rest>=.4);
    assert.ok(frame.keel.gap>0);
    assert.equal(frame.axis.reason,mode==='manual'?'manual':'envelope');
    if(mode==='blocked'){
      assert.ok(frame.keel.bound>0&&frame.keel.closing>0);
      assert.deepEqual(frame.orbitActions,[]);
      assert.ok(!log.some(e=>e.stop));
    }
  }
}
