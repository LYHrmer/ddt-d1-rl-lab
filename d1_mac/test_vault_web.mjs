// node d1_mac/test_vault_web.mjs SITE
// Re-run the deployed controller and actuator FIFO with the WASM plant
// destroyed. The copied observation log contains no simulator state.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const root=path.resolve(process.argv[2]);
const url=name=>pathToFileURL(path.join(root,name)).href;
const {VaultSession}=await import(url('vault_driver.js'));
const {loadMuJoCo}=await import(url('drive_wasm.js'));
const {servo,targets}=await import(url('axis_io.js'));
const engine=await loadMuJoCo(url('mujoco')+'/');
const robot=fs.readFileSync('.d1-mjcf/robot.xml','utf8');
const {vaultTerrain,vaultStopTerrain,vault}=JSON.parse(fs.readFileSync(path.join(root,'controller.json'),'utf8'));
for(const name of ['vault_io','vault_gap','vault_policy','keel_sensor','keel_policy','keel_io',
                   'axis_vision','axis_policy','axis_io','axis_sensor','flux_policy']){
  const text=fs.readFileSync(path.join(root,name+'.js'),'utf8');
  assert.doesNotMatch(text,/\b(?:xmat|xpos|qpos|qvel|ncon|mocap_pos|geom_xpos|geom_xmat|mj_[a-zA-Z]+)\b/);
}
const probe=new VaultSession(engine,robot,vaultTerrain,vault,0);
assert.equal(probe.sim.m.nsensordata,38);
const Controller=probe.controller.constructor;
probe.dispose();

function record(mode){
  const log=[];
  // Capture the actual 250 Hz quantized encoder input and corresponding
  // applied torques. Intercept the boundary without changing any readings.
  let feedback;
  const module=new Proxy(engine,{get(M,key){
    if(key==='mj_sensorVel')return (m,d)=>{
      M.mj_sensorVel(m,d);
      feedback=d.sensordata.slice();
    };
    if(key==='mj_step')return (m,d)=>{
      if(feedback)log.push({feedback,torques:d.ctrl.slice()});
      feedback=null;
      M.mj_step(m,d);
    };
    return M[key];
  }});
  const {sample,command}=Controller.prototype;
  Controller.prototype.sample=function(data){
    log.push({packet:data.slice()});
    sample.call(this,data);
  };
  Controller.prototype.command=function(read,stop){
    const rows=[];
    const cmd=command.call(this,request=>{
      const depth=read(request);
      rows.push(depth.slice());
      return depth;
    },stop);
    log.push({stop,rows,cmd:structuredClone(cmd),gaps:this.policy.gaps?.slice()??null});
    return cmd;
  };
  const lane=mode==='blocked'?vaultStopTerrain:vaultTerrain;
  const session=new VaultSession(module,robot,lane,vault,0);
  let tick=0,frame;
  try{
    do{
      const stop=mode==='manual'&&tick===45;
      frame=session.drive(++tick*20,{speed:stop?0:2.1,side:0,turn:0,stop,paused:false},()=>[],()=>[]);
    }while(frame.status==='driving'&&tick<1000);
  }finally{
    session.dispose();
    Object.assign(Controller.prototype,{sample,command});
  }
  return {frame,tick,log};
}

for(const mode of ['moving','manual','blocked']){
  const {frame,tick,log}=record(mode);
  const c=new Controller(vault);
  let steps=0,scans=0,torques=0,predictions=0,queued=targets(),u=queued;
  for(const event of log){
    if(event.packet){
      c.sample(event.packet);
      event.packet.fill(NaN);
    }else if(event.feedback){
      assert.deepEqual(servo(event.feedback,u),event.torques);
      torques++;
    }else{
      let i=0;
      const cmd=c.command(spec=>{
        const depth=event.rows[i++];
        assert.equal(depth.length,spec.length.length);
        return depth;
      },event.stop);
      assert.deepEqual(cmd,event.cmd);
      assert.deepEqual(c.policy.gaps?.slice()??null,event.gaps);
      if(event.gaps){
        assert.equal(event.gaps.length,2);
        assert.ok(event.gaps.every(Number.isFinite));
        predictions++;
      }
      assert.equal(event.rows.length,i);
      u=queued;
      queued=targets(cmd);
      steps++;
      scans+=i;
    }
  }
  assert.equal(steps,tick);
  assert.equal(c.est.count,100+tick*10);
  assert.equal(torques,50+tick*5);
  assert.deepEqual(c.est.travel,frame.axis.travel);
  assert.equal(frame.keel.fixes,c.est.fixes);
  assert.equal(frame.keel.rolls,c.est.rolls);
  assert.ok(c.est.fixes>0&&c.est.rolls>0);
  console.log(JSON.stringify({mode,status:frame.status,t:frame.t,...frame.keel,
    steps,scans,samples:c.est.count,torques,predictions,rest:frame.axis.rest,reason:frame.axis.reason}));
  if(mode==='moving'){
    assert.equal(frame.status,'finish');
    assert.deepEqual(frame.orbitActions,['jump','jump','jump']);
    assert.ok(Math.abs(frame.y)<.29&&frame.x>=frame.goal);
    assert.ok(predictions>0);
    assert.equal(frame.vault.forecasts.length,3);
    for(const f of frame.vault.forecasts){
      assert.deepEqual(log.filter(e=>e.cmd)[f.start-1].gaps,f.initial);
      assert.ok(f.revised.every(Number.isFinite));
    }
    console.log(JSON.stringify(frame.vault.forecasts));
  }else{
    assert.equal(frame.status,'veto');
    assert.equal(frame.axis.braking,100);
    assert.ok(frame.axis.rest>=.4&&frame.keel.gap>0);
    assert.equal(frame.axis.reason,mode==='manual'?'manual':'envelope');
    if(mode==='blocked'){
      assert.ok(frame.keel.bound>0&&frame.keel.closing>0);
      assert.deepEqual(frame.orbitActions,[]);
      assert.ok(!log.some(e=>e.stop));
    }
  }
}
