// node d1_mac/test_prism_web.mjs SITE
// Destroy the WASM plant, then give a fresh Node process the policy and
// readouts only. Expected outputs and scoring data stay in the parent.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {serialize,deserialize} from 'node:v8';

if(process.argv[2]==='--readouts'){
  const {PrismController}=await import('./prism_io.js');
  const {servo,targets}=await import('./axis_io.js');
  const {weights,log}=deserialize(fs.readFileSync(0));
  const c=new PrismController(weights);
  const commands=[],torques=[];
  let queued=targets(),applied=queued,scans=0;
  for(const row of log){
    if(row.packet){
      c.sample(row.packet);
      row.packet.fill(NaN);
    }else if(row.feedback){
      // PD receives encoder channels only. Keep the IMU slots poisoned.
      const packet=new Float64Array(38).fill(NaN);
      packet.set(row.feedback,6);
      torques.push(servo(packet,applied));
    }else{
      let i=0;
      const cmd=c.command(spec=>{
        const z=row.depths[i++];
        assert.equal(z.length,spec.length.length);
        return z;
      },row.stop);
      assert.equal(i,row.depths.length);
      scans+=i;
      commands.push(structuredClone({cmd,choice:c.policy.choice}));
      applied=queued;
      queued=targets(cmd);
    }
  }
  const {count,travel,fixes,rolls}=c.est;
  fs.writeFileSync(1,serialize({commands,torques,scans,count,travel,fixes,rolls}));
}else{
  const site=path.resolve(process.argv[2]);
  const url=name=>pathToFileURL(path.join(site,name)).href;
  const {PrismSession}=await import(url('prism_driver.js'));
  const {loadMuJoCo}=await import(url('drive_wasm.js'));
  const engine=await loadMuJoCo(url('mujoco')+'/');
  const robot=fs.readFileSync('.d1-mjcf/robot.xml','utf8');
  const {prismTerrain,prismStopTerrain,prism}=JSON.parse(fs.readFileSync(path.join(site,'controller.json'),'utf8'));
  const probe=new PrismSession(engine,robot,prismTerrain,prism,0);
  assert.equal(probe.sim.m.nsensordata,38);
  const Controller=probe.controller.constructor;
  probe.dispose();
  assert.throws(()=>new Controller({...prism,prism:0}),/Invalid Prism model/);

  function record(mode){
    const log=[],commands=[],torques=[];
    // Copy sensory inputs and actuator outputs from the running plant.
    let feedback;
    const module=new Proxy(engine,{get(M,key){
      if(key==='mj_sensorVel')return (m,d)=>{
        M.mj_sensorVel(m,d);
        feedback=d.sensordata.slice();
      };
      if(key==='mj_step')return (m,d)=>{
        if(feedback){
          assert.equal(feedback.length,38);
          log.push({feedback:feedback.slice(6)});
          torques.push(d.ctrl.slice());
          feedback=null;
        }
        M.mj_step(m,d);
      };
      return M[key];
    }});
    const {sample,command}=Controller.prototype;
    Controller.prototype.sample=function(data){
      assert.equal(data.length,38);
      log.push({packet:data.slice()});
      sample.call(this,data);
    };
    Controller.prototype.command=function(read,stop){
      const depths=[];
      const cmd=command.call(this,request=>{
        const z=read(request);
        depths.push(z.slice());
        return z;
      },stop);
      log.push({stop,depths});
      commands.push(structuredClone({cmd,choice:this.policy.choice}));
      return cmd;
    };
    const terrain=mode==='blocked'?prismStopTerrain:prismTerrain;
    const session=new PrismSession(module,robot,terrain,prism,0);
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
    return {frame,tick,log,commands,torques};
  }

  const dir=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'prism-readouts-')));
  try{
    fs.copyFileSync(new URL(import.meta.url),path.join(dir,'verify.mjs'));
    fs.writeFileSync(path.join(dir,'package.json'),'{"type":"module"}');
    for(const name of ['prism_io','prism_value','prism_policy','vault_gap','vault_policy',
                       'keel_sensor','keel_policy','keel_io','axis_vision','axis_policy',
                       'axis_io','axis_sensor','flux_policy']){
      const source=fs.readFileSync(path.join(site,name+'.js'),'utf8');
      assert.doesNotMatch(source.replace(/^\s*\/\/.*$/gm,''),/\b(?:xmat|xpos|qpos|qvel|ncon|mocap_pos|geom_xpos|geom_xmat|mj_[a-zA-Z]+|mujoco|Physics|controller\.json)\b/);
      fs.writeFileSync(path.join(dir,name+'.js'),source);
    }
    // Do not send training history or the fixed comparator's lookup table.
    const {ensemble,weights}=prism.prism;
    const net={...prism,prism:{weights,ensemble:ensemble.map(({mu,scale,layers})=>({mu,scale,layers}))}};
    for(const mode of ['moving','manual','blocked']){
      const {frame,tick,log,commands,torques}=record(mode);
      const child=spawnSync(process.execPath,['--permission','--allow-fs-read='+dir,'verify.mjs','--readouts'],{
        cwd:dir,env:{},input:serialize({weights:net,log}),maxBuffer:128<<20});
      assert.equal(child.status,0,child.stderr?.toString()||String(child.error));
      const result=deserialize(child.stdout);
      assert.equal(result.count,100+tick*10);
      assert.equal(result.commands.length,tick);
      assert.equal(result.torques.length,50+tick*5);
      assert.deepEqual(result.travel,frame.axis.travel);
      assert.equal(frame.keel.fixes,result.fixes);
      assert.equal(frame.keel.rolls,result.rolls);
      assert.ok(result.fixes>0&&result.rolls>0);
      for(const [i,entry] of commands.entries())assert.deepEqual(result.commands[i],entry);
      for(const [i,u] of torques.entries())assert.deepEqual(result.torques[i],u);
      const predictions=commands.filter(e=>e.choice).length;
      console.log(JSON.stringify({mode,status:frame.status,t:frame.t,...frame.keel,steps:tick,
        scans:result.scans,samples:result.count,torques:torques.length,predictionFrames:predictions,
        rest:frame.axis.rest,reason:frame.axis.reason}));
      if(mode==='moving'){
        assert.equal(frame.status,'finish');
        assert.deepEqual(frame.orbitActions,['jump','jump','jump']);
        assert.ok(Math.abs(frame.y)<.29&&frame.x>=frame.goal);
        assert.ok(predictions>0);
        assert.equal(frame.prism.forecasts.length,3);
        for(const f of frame.prism.forecasts){
          assert.deepEqual(commands[f.start-1].choice,f.initial);
          assert.deepEqual(commands[f.start+7].choice,f.revised);
          for(const {index,pred} of [f.initial,f.revised]){
            assert.ok(pred.length>1&&pred[index]);
            assert.ok(pred.every(r=>r.length===16&&r.every(Number.isFinite)));
            assert.equal(pred[index][11],Math.max(...pred.map(row=>row[11])));
            for(const row of pred)for(let j=0;j<4;j++){
              assert.ok(row[12+j]>=0&&row[12+j]<=row[j]&&row[j]<=.20);
              assert.ok(row[6+j]>=0&&row[6+j]<=1);
            }
          }
        }
        console.log(JSON.stringify(frame.prism.forecasts.map(({start,initial,revised})=>({
          start,proposed:initial.index,chosen:revised.index,choices:revised.pred.length,
          forecast:revised.pred[revised.index]}))));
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
  }finally{
    fs.rmSync(dir,{recursive:true,force:true});
  }
}
