// node d1_mac/test_pivot_web.mjs SITE
// Destroy the WASM plant, then give a fresh Node process the policy and
// readouts only. Expected outputs and scoring data stay in the parent.
import assert from 'node:assert/strict';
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
  return structuredClone({cmd,choice:p.choice,option:p.option,brakeChoice:p.brakeChoice,latent:p.latent,motor:p.motor,
    stop:p.stopTrace.at(-1),decisions:p.decisionLog.filter(e=>e.tick===p.tick),effects:p.effects.filter(e=>e.tick===p.tick),
    plans:p.plans.filter(plan=>plan.tick===p.tick)});
}

if(process.argv[2]==='--readouts'){
  const {PivotController}=await import('./pivot_io.js');
  const {servo,targets}=await import('./axis_io.js');
  const {weights,log}=deserialize(fs.readFileSync(0));
  const c=new PivotController(weights);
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
  const {PivotSession}=await import(url('pivot_driver.js'));
  const {loadMuJoCo}=await import(url('drive_wasm.js'));
  const engine=await loadMuJoCo(url('mujoco')+'/');
  const robot=fs.readFileSync('.d1-mjcf/robot.xml','utf8');
  const {pivotTerrain,pivotStopTerrain,pivotPairStopTerrain,pivot}=JSON.parse(fs.readFileSync(path.join(site,'controller.json'),'utf8'));
  const probe=new PivotSession(engine,robot,pivotTerrain,pivot,0);
  assert.equal(probe.sim.m.nsensordata,38);
  const Controller=probe.controller.constructor;
  const net=structuredClone(probe.controller.policy.net);
  probe.dispose();
  assert.throws(()=>new Controller({...pivot,pivot:0}),/Invalid Pivot model/);

  for(const bad of [{threshold:Infinity},{w:pivot.pivot.w.slice(0,-1)},{brake:[[0,1,2,3]]},{stopping:[[NaN]]}])
    assert.throws(()=>new Controller({...pivot,pivot:{...pivot.pivot,...bad}}),/Invalid Pivot model/);

  for(const bad of [{critic:[]},{critic:[{}]},{critic:null},{critic:[{}],cut:Infinity}])
    assert.throws(()=>new Controller({...pivot,pivot:{...pivot.pivot,...bad}}),/Invalid Pivot/);

  const {critic,unpack}=await import(url('pivot_value.js'));
  const input=Array(48).fill(0);
  const head=n=>({mu:input,scale:input.map(()=>1),
    layers:[[Array(n).fill(input),[.4,-.7,.9].slice(0,n)]]});
  for(const n of [1,2]){
    unpack({...pivot.pivot,cut:0,critic:[head(n)]});
    for(const flag of [0,.49,.5,1]){
      const context=input.slice();
      context[1]=flag;
      assert.equal(critic([head(n)],context),Math.tanh(n===1||flag>=.5 ? .4 : -.7));
    }
  }
  assert.throws(()=>unpack({...pivot.pivot,cut:0,critic:[head(3)]}),/Invalid Pivot critic output/);

  function record(mode){
    const log=[],commands=[],torques=[];
    // Copy sensory inputs and actuator outputs from the running plant.
    let feedback,inspect,brakeX;
    const crossings=[];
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
      log.push({stop,depths});
      commands.push(controlFrame(this,cmd));
      return cmd;
    };
    const terrain=mode==='blocked'?pivotStopTerrain:mode==='pair'?pivotPairStopTerrain:pivotTerrain;
    const session=new PivotSession(module,robot,terrain,pivot,0);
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
      }while(frame.status==='driving'&&tick<1000);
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
    return {frame,tick,log,commands,torques,crossings,hold};
  }

  const dir=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'pivot-readouts-')));
  try{
    fs.copyFileSync(new URL(import.meta.url),path.join(dir,'verify.mjs'));
    fs.writeFileSync(path.join(dir,'package.json'),'{"type":"module"}');
    for(const name of ['pivot_io','pivot_value','pivot_policy',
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
      'motor','balance','epoch','fk','goal','edges','scale','flow','axis','keel','vault','gap','prism','span','pivot'
    ].sort());
    assert.deepEqual(Object.keys(net.pivot).sort(),['brake',
      ...('critic' in pivot.pivot?['critic','cut']:[]),...('stopping' in pivot.pivot?['stopping']:[]),'threshold','w']);
    assert.deepEqual(Object.keys(net.gap).sort(),['basis','bias','mean','weights']);
    for(const m of [...net.span.models,...net.prism.ensemble,...(net.pivot.critic??[])]){
      assert.ok(!('loss' in m)&&!('seed' in m));
    }
    let reference;
    for(const mode of ['moving','manual','blocked','pair']){
      const {frame,tick,log,commands,torques,crossings,hold}=record(mode);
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
      assert.deepEqual(stops,frame.pivot.stopTrace);
      assert.equal(stops.length,frame.axis.reason==='forecast'&&net.pivot.stopping?300:0);
      for(const [k,[t,decel,lean,u]] of stops.entries()){
        assert.equal(t,stops[0][0]+k);
        assert.ok(decel>0&&decel<=.21&&Math.abs(lean)<=.17&&u>=0);
      }
      const effects=commands.flatMap(e=>e.effects);
      assert.deepEqual(effects,frame.pivot.effects);
      const plans=commands.flatMap(e=>e.plans);
      assert.deepEqual(plans,frame.span.plans);
      const decisions=commands.flatMap(e=>e.decisions);
      assert.deepEqual(decisions,frame.pivot.decisions);
      for(const d of decisions){
        assert.ok(d.x.length===48&&d.x.every(Number.isFinite));
        assert.ok(d.kind==='first'||d.kind==='next');
        assert.ok(net.pivot.critic?Number.isFinite(d.adv)&&Math.abs(d.adv)<=1:d.adv===null);
        if(d.kind==='next')assert.equal(d.x[23],1);
      }
      const usage={};
      for(const effect of effects){
        const {stage,index,q,option,x,tick,gate,margin,u,visible}=effect;
        const brake=stage==='brake';
        assert.ok(['load','flight','recover','approach','brake'].includes(stage));
        assert.equal(x.length,brake?4:36);
        assert.ok(x.every(Number.isFinite));
        assert.ok(gate>=0&&gate<=1&&u.length===8&&u.every(Number.isFinite));
        const entry=commands[tick-1];
        if(brake){
          assert.ok(q.length===3&&q.every(Number.isFinite));
          assert.equal(index,q.indexOf(Math.max(...q)));
          assert.equal(entry.brakeChoice,index);
          const p=plans.find(p=>p.stage==='approach'&&p.tick===tick);
          assert.ok(p&&p.x[19]<=.14&&p.x[26]>=2);
          const best=p.pred.slice(0,6).reduce((a,row,j)=>row[14]>p.pred[a][14]?j:a,0);
          assert.equal(option,index===2?6:index===1?5:p.index===6?best:p.index);
          assert.equal(gate,Number(index!==0));
        }else{
          assert.ok(x.every(v=>Math.abs(v)<=1.5));
          assert.equal(visible,!!x[23]);
          const d=decisions.find(d=>d.tick===effect.anchor);
          assert.ok(d&&d.tick<=tick&&d.adv===effect.adv);
          const factor=d.adv===null?1:Math.min(1,Math.max(0,(d.adv-net.pivot.cut)*8));
          assert.equal(gate,Math.min(1,Math.max(0,margin)*2)*factor);
          if(gate===0)assert.ok(u.every(v=>v===0));
          assert.deepEqual(entry.motor,u);
          assert.ok(entry.latent.length===12&&entry.latent.every(v=>Math.abs(v)<=1));
        }
        const z=usage[stage]??=[0,0,0,0];
        z[0]++;
        if(gate===0)z[1]++;
        if(u.some(Boolean)||brake&&index!==0)z[2]++;
        if(visible&&gate>0)z[3]++;
      }
      for(const plan of plans){
        if(plan.stage==='approach')assert.ok(effects.some(e=>e.stage==='brake'&&e.tick===plan.tick));
        assert.ok(['air','land','approach'].includes(plan.stage));
        assert.ok(Number.isInteger(plan.index)&&plan.pred[plan.index]);
        assert.equal(plan.path.length,24);
        assert.ok(plan.path.every(row=>row.length===24&&row.every(Number.isFinite)));
        assert.equal(plan.x.length,87);
        assert.equal(plan.pred.length,7);
        assert.ok(plan.pred.every(row=>row.length===15&&row.every(Number.isFinite)));
        const allowed=plan.x[26]<2||plan.x[19]>.14?6:7;
        assert.ok(plan.index<allowed);
        if(allowed===6)assert.equal(plan.pred[6][14],-100);
        assert.equal(plan.pred[plan.index][14],Math.max(...plan.pred.slice(0,allowed).map(row=>row[14])));
      }
      console.log(JSON.stringify({mode,status:frame.status,t:frame.t,...frame.keel,steps:tick,crossings,hold,
        stopFeedback:stops.length,anchors:decisions.map(d=>[d.tick,d.kind,d.adv]),usage,effects:effects.map(e=>[e.tick,e.stage,e.index??Number(e.gate>0),e.option??Number(e.visible)]),
        scans:result.scans,samples:result.count,torques:torques.length,plans:plans.map(p=>[p.tick,p.stage,p.index]),
        rest:frame.axis.rest,reason:frame.axis.reason}));
      if(mode==='moving'){
        assert.equal(frame.status,'finish');
        assert.deepEqual(frame.orbitActions,['jump','jump','jump']);
        assert.ok(Math.abs(frame.y)<.29&&frame.x>=frame.goal);
        for(const stage of ['air','land'])assert.ok(plans.some(p=>p.stage===stage));
        assert.equal(frame.span.forecasts.length,3);
        for(const stage of ['load','flight','recover'])assert.ok(usage[stage][0]>=3);
        assert.ok(effects.some(e=>e.visible&&e.stage!=='brake'));
        assert.ok(effects.some((e,i)=>i&&e.visible&&e.stage!=='brake'&&
          effects[i-1].visible&&effects[i-1].tick+1===e.tick));
        for(const f of frame.span.forecasts){
          assert.ok(effects.some(e=>e.tick===f.start+8&&e.stage==='load'));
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
        console.log(JSON.stringify(frame.span.forecasts.map(({start,initial,revised})=>({
          start,proposed:initial.index,chosen:revised.index,choices:revised.pred.length,
          forecast:revised.pred[revised.index]}))));
      }else{
        assert.equal(frame.status,'veto');
        assert.equal(frame.axis.braking,mode==='manual'?100:300);
        assert.ok(frame.axis.rest>=.4&&frame.keel.gap>0);
        if(mode==='manual')assert.equal(frame.axis.reason,'manual');
        else{
          if(frame.axis.reason==='forecast'){
            assert.equal(effects.at(-1).index,2);
            assert.equal(effects.at(-1).option,6);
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
