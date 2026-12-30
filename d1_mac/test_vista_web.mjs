// node d1_mac/test_vista_web.mjs SITE
// Destroy the WASM plant, then give a fresh Node process the policy and
// readouts only. Expected outputs and scoring data stay in the parent.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {serialize,deserialize} from 'node:v8';
import {isDeepStrictEqual} from 'node:util';

function controlFrame(c,cmd){
  const p=c.policy;
  // Capture each prediction exactly once on its original controller tick.
  assert.equal(p.plans.length,0);
  return structuredClone({cmd,choice:p.choice,latent:p.latent,
    stop:p.stopTrace.at(-1),effect:p.effects.at(-1)});
}

if(process.argv[2]==='--readouts'){
  const {VistaController}=await import('./vista_io.js');
  const {servo,targets}=await import('./axis_io.js');
  const {weights,log}=deserialize(fs.readFileSync(0));
  const c=new VistaController(weights);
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
      commands.push(controlFrame(c,cmd));
      applied=queued;
      queued=targets(cmd);
    }
  }
  const {count,travel,fixes,rolls}=c.est;
  fs.writeFileSync(1,serialize({commands,torques,scans,count,travel,fixes,rolls}));
}else{
  const site=path.resolve(process.argv[2]);
  const url=name=>pathToFileURL(path.join(site,name)).href;
  const {VistaSession}=await import(url('vista_driver.js'));
  const {loadMuJoCo}=await import(url('drive_wasm.js'));
  const engine=await loadMuJoCo(url('mujoco')+'/');
  const robot=fs.readFileSync('.d1-mjcf/robot.xml','utf8');
  const {vistaTerrain:cedarTerrain,vistaStopTerrain:cedarStopTerrain,vistaPairStopTerrain:cedarPairStopTerrain,vista:cedar}=JSON.parse(fs.readFileSync(path.join(site,'controller.json'),'utf8'));
  const probe=new VistaSession(engine,robot,cedarTerrain,cedar,0);
  assert.equal(probe.sim.m.nsensordata,38);
  const Controller=probe.controller.constructor;
  const {parameters}=await import(url('vista_io.js'));
  const net=structuredClone(parameters(cedar));
  probe.dispose();
  assert.throws(()=>new Controller({...cedar,cedar:0}),/Invalid Vista model/);

  const {model,predict}=cedar.cedar;
  const badShape=structuredClone(model);
  badShape[0][1].pop();
  const invalid=structuredClone(model);
  invalid[1][0][0]=NaN;
  for(const bad of [{model:[]},{model:badShape},{model:invalid},{predict:null},{predict:predict.slice(1)}])
    assert.throws(()=>new Controller({...cedar,cedar:{...cedar.cedar,...bad}}),/Invalid Cedar/);
  const {NH,RANGE,LIMIT,TORQUE}=await import(url('cedar_value.js'));
  const {targets,servo}=await import(url('axis_io.js'));

  function record(mode){
    const log=[],commands=[],torques=[];
    // Copy sensory inputs and actuator outputs from the running plant.
    let feedback,inspect,brakeX;
    const crossings=[],display=[];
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
        inspect?.(m,d);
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
      if(this.policy.braking===1)brakeX=session.sim.d.qpos[0];
      display.push([session.sim.d.qpos[0],...session.ids.map(i=>session.sim.d.geom_xpos[i*3])]);
      log.push({stop,depths});
      commands.push(controlFrame(this,cmd));
      return cmd;
    };
    const terrain=mode==='blocked'?cedarStopTerrain:mode==='pair'?cedarPairStopTerrain:cedarTerrain;
    const session=new VistaSession(module,robot,terrain,cedar,0);
    // A separate, score-only audit. Do not add these values to the log.
    const {ids,sim}=session,parts=[];
    for(let j=0;j<sim.m.ngeom;j++){
      const m=sim.m;
      if(m.geom_bodyid[j]&&!ids.some(k=>m.geom_bodyid[k]===m.geom_bodyid[j])&&
        ((m.geom_contype[j]&m.geom_conaffinity[ids[0]])||(m.geom_conaffinity[j]&m.geom_contype[ids[0]])))
        parts.push(j);
    }
    assert.ok(sim.wheels.every(w=>parts.includes(w)));
    const required=mode==='moving'?3:mode==='pair'?1:0;
    for(let i=0;i<required;i++)crossings.push({gap:.4,air:0,streak:0});
    inspect=(m,d)=>{
      for(const [i,mark] of crossings.entries()){
        const dx=d.qpos[0]-d.geom_xpos[3*ids[i]];
        if(mark.speed===undefined&&dx>=0){
          mark.speed=d.qvel[0];
          mark.over=Math.abs(d.qpos[1]-terrain.movers[i].y)+.30<terrain.movers[i].hy;
          mark.airAtCentre=d.ncon===0;
        }
        mark.streak=d.ncon||Math.abs(dx)>1.05?0:mark.streak+1;
        mark.air=Math.max(mark.air,mark.streak);
        for(const part of parts)
          mark.gap=Math.min(mark.gap,engine.mj_geomDistance(m,d,part,ids[i],.40,null));
      }
    };
    let tick=0,frame,hold;
    try{
      do{
        const stop=mode==='manual'&&tick===45;
        frame=session.drive(++tick*20,{speed:stop?0:2.1,side:0,turn:0,stop,paused:false},()=>[],()=>[]);
        if(frame.status==='driving')assert.equal(frame.cedarPoses,undefined);
      }while(frame.status==='driving'&&tick<1000);
      assert.equal(frame.cedarPoses.length,tick);
      for(const [k,pose] of frame.cedarPoses.entries()){
        assert.equal(pose.t,k*.02);
        assert.deepEqual([pose.x,...pose.railX],display[k]);
        assert.ok(Object.keys(pose.bodies).length>=17);
      }
      // Preserve the 2-second snapshot, then apply the same latched brake
      // without any new stop command for another 2,000 physics samples.
      if(mode==='pair'||mode==='blocked'){
        assert.equal(frame.status,'veto');
        assert.equal(frame.axis.braking,100);
        assert.ok(frame.axis.rest>=.4&&frame.keel.gap>0);
        const rest=sim.rest,x=frame.x,gap=frame.keel.gap;
        for(let i=0;i<200;i++){
          session.advance();
          tick++;
          assert.equal(session.terminal,'veto');
          assert.equal(sim.rest,rest+(i+1)*10);
          assert.ok(session.gap>0);
        }
        hold={rest2:frame.axis.rest,gap2:gap,extraTravel:session.state.x-x};
        const [centre,amplitude]=terrain.rails[mode==='pair'?1:0];
        assert.ok(x+Math.max(0,hold.extraTravel)<centre-amplitude);
        frame=session.drive(tick*20,{speed:2.1,stop:false,side:0,turn:0,paused:false},()=>[],()=>[]);
        assert.equal(frame.axis.braking,300);
      }
    }finally{
      session.dispose();
      Object.assign(Controller.prototype,{sample,command});
    }
    for(const mark of crossings){
      assert.ok(mark.over&&mark.airAtCentre&&mark.speed>=1.8&&mark.air>100&&mark.gap>0,JSON.stringify(mark));
    }
    if(mode==='pair'){
      const edge=terrain.rails[0][0]+terrain.rails[0][1];
      assert.ok(brakeX>edge&&frame.x>edge+1.05);
    }
    return {frame,tick,log,commands,torques,crossings,hold,events:session.controller.policy.events};
  }

  const dir=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'cedar-readouts-')));
  try{
    fs.copyFileSync(new URL(import.meta.url),path.join(dir,'verify.mjs'));
    fs.writeFileSync(path.join(dir,'package.json'),'{"type":"module"}');
    for(const name of ['vista_io','vista_policy','cedar_io','cedar_value','cedar_policy','pivot_policy','pivot_value',
                       'span_io','span_value','span_policy',
                       'prism_io','prism_value','prism_policy','vault_gap','vault_policy',
                       'keel_sensor','keel_policy','keel_io','axis_vision','axis_policy',
                       'axis_io','axis_sensor','flux_policy']){
      const source=fs.readFileSync(path.join(site,name+'.js'),'utf8');
      assert.doesNotMatch(source.replace(/^\s*\/\/.*$/gm,''),/\b(?:xmat|xpos|qpos|qvel|ncon|mocap_pos|geom_xpos|geom_xmat|mj_[a-zA-Z]+|mujoco|Physics|controller\.json)\b/);
      fs.writeFileSync(path.join(dir,name+'.js'),source);
    }
    // Serialize only the deployment parameters used by the isolated controller.
    assert.deepEqual(Object.keys(net).sort(),[
      'motor','balance','epoch','fk','goal','edges','scale','flow','axis','keel','vault','gap','prism','span','cedar','vista'
    ].sort());
    assert.deepEqual(Object.keys(net.cedar).sort(),['model','predict']);
    assert.deepEqual(Object.keys(net.gap).sort(),['basis','bias','mean','weights']);
    for(const m of [...net.span.models,...net.prism.ensemble]){
      assert.ok(!('loss' in m)&&!('seed' in m));
    }
    let reference;
    for(const mode of ['moving','manual','blocked','pair']){
      const {frame,tick,log,commands,torques,crossings,hold,events}=record(mode);
      if(mode==='moving')reference={log,commands,torques};
      if(mode==='pair'){
        // A taller second rail must not change the decisions before the
        // first difference in the two raw measurement streams.
        let inputs=0,outputs=0,motors=0;
        while(inputs<Math.min(reference.log.length,log.length)&&
              isDeepStrictEqual(reference.log[inputs],log[inputs])){
          const row=log[inputs++];
          if(row.depths){
            assert.deepEqual(reference.commands[outputs],commands[outputs]);
            outputs++;
          }
          if(row.feedback){
            assert.deepEqual(reference.torques[motors],torques[motors]);
            motors++;
          }
        }
        assert.ok(outputs>0&&outputs<tick);
        assert.ok(log[inputs].depths&&reference.log[inputs].depths);
        console.log(JSON.stringify({prefixCommands:outputs,prefixTorques:motors,
          firstChange:log[inputs].depths?'depth':'proprioception'}));
      }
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
      const stops=commands.flatMap(e=>e.stop?[e.stop]:[]);
      assert.deepEqual(stops,frame.cedar.stopTrace);
      assert.equal(stops.length,frame.axis.reason==='forecast'?300:0);
      for(const [k,[t,decel,lean,u]] of stops.entries()){
        assert.equal(t,stops[0][0]+k);
        const d=mode==='pair' ? .065 : .20;
        assert.ok(decel>=d*.84&&decel<=d*1.16);
        assert.ok(Math.abs(lean)<=(mode==='pair' ? .17 : .14)&&u>=0&&u<=34);
      }
      const effects=commands.map(e=>e.effect);
      assert.deepEqual(effects,frame.cedar.effects);
      assert.equal(effects.length,tick);
      // Independently cross-check the browser's delayed torque meter against
      // actual WASM controls on all five pulses, including saturation. The last
      // command is still queued, so there is no associated feedback sample.
      const packets=log.filter(row=>row.feedback).map(({feedback})=>[...Array(6).fill(NaN),...feedback]);
      const meter=frame.cedar.feedback;
      assert.equal(meter.length,tick-1);
      for(const [k,{tick:t,first,peak}] of meter.entries()){
        const e=effects[k],i=50+5*(k+1);
        assert.equal(t,e.tick);
        const updates=Array.from({length:5},(_,j)=>{
          const packet=packets[i+j],actual=Array.from(torques[i+j]);
          assert.deepEqual(servo(packet,e.issued),actual);
          assert.ok(actual.every((v,c)=>Math.abs(v)<=TORQUE[c%4]));
          return servo(packet,e.base).map((v,c)=>Math.abs(actual[c]-v));
        });
        assert.deepEqual(first,updates[0]);
        assert.deepEqual(peak,first.map((_,c)=>Math.max(...updates.map(row=>row[c]))));
      }
      const physical=[1e-6,1e-9].map(epsilon=>{
        const channels=[0,0,0,0,0],ticks=channels.slice();
        for(const [k,{first,peak}] of meter.entries()){
          const {issued,base,stage}=effects[k];
          if(stage==='brake')continue;
          const count=[0,0,0,0,0];
          for(const [i,v] of issued.entries()){
            if(Math.abs(v-base[i])<=epsilon)continue;
            const cap=TORQUE[i%4];
            count[0]++;
            count[1]+=first[i]>epsilon;
            count[2]+=peak[i]>epsilon;
            count[3]+=peak[i]>=.01*cap;
            count[4]+=peak[i]>=.05*cap;
          }
          count.forEach((v,i)=>{channels[i]+=v;ticks[i]+=v>0});
        }
        return {epsilon,channels,ticks};
      });
      const trace=effects.map(e=>[e.tick,e.stage,e.index,Number(e.gate>0),Number(e.visible),e.limited]);
      const discrete_sha256=createHash('sha256').update(JSON.stringify(trace)).digest('hex');
      const usage={},split=[0,0,0,0];
      let limited=0,visibleActive=0,active=0,flips=0,slow=0,leads=0;
      for(const [k,e] of effects.entries()){
        const {stage,index,q,gate,u,raw,visible,base,issued,neutral,lead,pre}=e;
        assert.equal(e.tick,k+1);
        assert.ok(['cruise','load','push','tuck','extend','recover','brake'].includes(stage));
        assert.ok(lead>=0&&Math.abs(pre)<=1.05);
        if(lead>0)assert.ok(e.jumpQ>0&&e.stage==='load'&&e.spatial);
        if(e.spatial)assert.ok(e.spatial.length===7&&e.spatial.every(Number.isFinite));
        assert.ok(gate>=0&&gate<=1&&q.length===2&&q.every(Number.isFinite));
        assert.ok(q[0]>=0&&q[0]<=1);
        assert.equal(index,stage==='brake'&&frame.axis.reason==='forecast'?2:Number(q[0]>0));
        if(index===1)assert.ok(visible);
        if(stage==='brake')assert.equal(gate+q[0],0);
        assert.ok(commands[k].latent.length===NH&&commands[k].latent.every(v=>Math.abs(v)<=1));
        for(const a of [u,raw])assert.ok(a.length===8&&a.every(Number.isFinite));
        for(const a of [base,issued,neutral])assert.ok(a.length===16&&a.every(Number.isFinite));
        // The command queue remains the source of truth for issued targets.
        assert.deepEqual(issued,Array.from(targets(commands[k].cmd)));
        if(gate===0&&!q[0])assert.deepEqual(issued,base);
        const diff=issued.map((v,i)=>v-base[i]);
        for(const [i,v] of issued.entries()){
          assert.ok(Math.abs(v)<=LIMIT[i%4]);
          if(Math.abs(diff[i])>1e-10){
            const range=RANGE[i%4]+1e-10;
            assert.ok(Math.abs(base[i]-neutral[i])<=range&&Math.abs(v-neutral[i])<=range);
          }
        }
        const mean=j=>(diff[j]+diff[j+4])/2;
        const steer=j=>(diff[j+4]-diff[j]-diff[j+8]+diff[j+12])/4;
        assert.deepEqual(u,[mean(1),mean(9),mean(2),mean(10),mean(3),mean(11),steer(3),steer(2)]);
        assert.equal(e.limited,raw.filter((v,i)=>Math.abs(v-u[i])>1e-5).length);
        for(let j=0;j<3;j++)split[j]+=Math.abs(u[j*2]-u[j*2+1])>1e-5;
        split[3]+=Math.abs(u[7])>1e-5;
        const changed=u.some(v=>Math.abs(v)>1e-6);
        const z=usage[stage]??=[0,0,0,0];
        z[0]++;
        z[1]+=gate===0;
        z[2]+=changed;
        z[3]+=changed&&visible;
        active+=changed;
        visibleActive+=changed&&visible;
        limited+=e.limited>0;
        slow+=index===1;
        leads+=lead>1e-6&&stage==='cruise'&&visible;
        if(k&&(gate>0)!==(effects[k-1].gate>0))flips++;
      }
      console.log(JSON.stringify({mode,status:frame.status,t:frame.t,...frame.keel,steps:tick,crossings,hold,
        physical,trace:process.env.D1_CEDAR_TRACE?trace:undefined,discrete_sha256,stopFeedback:stops.length,usage,split,limited,active,visibleActive,flips,slow,leads,
        scans:result.scans,samples:result.count,torques:torques.length,
        rest:frame.axis.rest,reason:frame.axis.reason}));
      if(mode==='moving'){
        assert.equal(frame.status,'finish');
        assert.deepEqual(frame.orbitActions,['jump','jump','jump']);
        assert.ok(Math.abs(frame.y)<.29&&frame.x>=frame.goal);
        assert.equal(events.length,3);
        for(const stage of ['cruise','load','push','tuck','extend','recover'])assert.ok(usage[stage][0]>=3);
        assert.ok(active&&visibleActive&&limited&&split.every(v=>v>0));
        assert.ok(effects.every(e=>e.gate===1)&&effects.some(e=>e.cadence&&Math.abs(e.cadence-1)>1e-5));
        assert.ok(effects.some((e,i)=>i&&e.visible&&effects[i-1].visible&&effects[i-1].tick+1===e.tick));
        for(const {start,early,decision} of events){
          assert.equal(effects[start+7].stage,'load');
          assert.deepEqual(commands[start-1].choice,early);
          assert.deepEqual(commands[start+7].choice,decision);
          for(const {index,pred} of [early,decision]){
            assert.ok(pred.length>1&&pred[index]);
            assert.ok(pred.every(r=>r.length===16&&r.every(Number.isFinite)));
            assert.equal(pred[index][11],Math.max(...pred.map(row=>row[11])));
            for(const row of pred)for(let j=0;j<4;j++){
              assert.ok(row[12+j]>=0&&row[12+j]<=row[j]&&row[j]<=.20);
              assert.ok(row[6+j]>=0&&row[6+j]<=1);
            }
          }
        }
        console.log(JSON.stringify(events.map(({start,early,decision})=>({
          start,proposed:early.index,chosen:decision.index,choices:decision.pred.length,
          forecast:decision.pred[decision.index]}))));
      }else{
        assert.equal(frame.status,'veto');
        assert.equal(frame.axis.braking,mode==='manual'?100:300);
        assert.ok(frame.axis.rest>=.4&&frame.keel.gap>0);
        if(mode==='manual')assert.equal(frame.axis.reason,'manual');
        else{
          if(frame.axis.reason==='forecast'){
            assert.equal(effects.at(-1).index,2);
            const first=effects.find(e=>e.index===2);
            assert.ok(first.visible&&first.q[1]>0);
            assert.ok(effects.slice(first.tick-1).every(e=>e.index===2&&e.stage==='brake'));
          }
          else{
            assert.equal(frame.axis.reason,'envelope');
            assert.ok(frame.keel.bound>0);
          }
          assert.deepEqual(frame.orbitActions,mode==='pair'?['jump']:[]);
          assert.ok(!log.some(e=>e.stop));
        }
      }
    }
  }finally{
    fs.rmSync(dir,{recursive:true,force:true});
  }
}
