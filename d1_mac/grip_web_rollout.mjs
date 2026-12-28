// End-to-end evaluation with the browser's actual Navigator and contact audit.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {audit,tractionStep} from './stair_observer.js';
import {Phase,Settle,Effect,Conditional,Horizon,Blend,Chain,Delta} from './grip_online.js';

export async function stairRunner(dir,mode,{settle=false,effect=false,conditional=false,horizon=false,blend=false,chain=false,delta=false,traction=false,effective=false,fork=null,inspect=null,sense=null}={}){
  const local=file=>import(pathToFileURL(resolve(dir,file)).href);
  const {Navigator}=await local('drive_adapter.js');
  const {loadMuJoCo,Physics,makeXML}=await local('drive_wasm.js');
  const {applyRoad}=await local('grip_online.js');
  const M=await loadMuJoCo('./mujoco');
  const params=JSON.parse(readFileSync(resolve(dir,'controller.json')));
  const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
  const round=v=>v==null?null:Math.round(v*10000)/10000;
  const sum=a=>a.reduce((x,y)=>x+y,0);
  // All candidate perturbations are exactly zero before a speed decrease.
  // During screening only, restore that common simulation prefix and its audit.
  // No state from either controller is used during final independent replays.
  const cache=new Map();
  const keys=['ax','ay','axleV','tick','v','speed','last','applied','driveTorque'];
  const dynamic=['qpos','qvel','ctrl','qacc_warmstart','efc_force'];
  function checkpoint(sim,nav,events,aux){
    const {p,...terrain}=nav.terrain;
    const {deltaPolicy,chainPolicy,blendPolicy,horizonPolicy,conditionalPolicy,effectPolicy,settlePolicies,settleTree,phasePolicy,phaseTree,phaseAlt,marginPolicy,marginAlt,marginTree,...grip}=nav.grip;
    return structuredClone({terrain,grip,events,aux,
      body:Object.fromEntries(keys.map(k=>[k,sim[k]])),
      data:Object.fromEntries(dynamic.map(k=>[k,sim.d[k].slice()]))});
  }
  function resume(sim,nav,events,stored){
    const {terrain,grip,events:e,aux,body,data}=structuredClone(stored);
    for(const name of ['surface','grade'])
      Object.setPrototypeOf(terrain[name],Object.getPrototypeOf(nav.terrain[name]));
    Object.assign(nav.terrain,terrain);Object.assign(nav.grip,grip);
    events.forEach((row,i)=>row.forEach((s,j)=>Object.assign(s,e[i][j])));
    Object.assign(sim,body);
    sim.d.time=body.tick*.02;
    for(const k of dynamic.slice(0,-1))sim.d[k].set(data[k]);
    M.mj_forward(sim.m,sim.d);
    sim.d.qacc_warmstart.set(data.qacc_warmstart);
    sim.d.efc_force.set(data.efc_force);
    return aux;
  }

  function run({speed,end=speed,mu=null,low=.38,high=.72,offset=0,start=3,duration=1.3,route='stairs_80'},weights,ablate,log){
    const course=params.courses.find(c=>c.id===route);
    const edges=course.profile.flatMap(([x,top],i,a)=>{
      const prev=a[i-1];
      return prev&&prev[0]===x&&top>prev[1]?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
    });
    assert.equal(edges.length,4);
    const enter=edges[0].x-.5,exit=edges.at(-1).x+.60;
    const wrapped=Object.create(M),force=new M.DoubleBuffer(6);
    const sim=new Physics(wrapped,makeXML(xml,course));
    const deployed=['pair','smoke','ablate'].includes(mode);
    const nav=new Navigator({...params,conditionalEnabled:conditional&&deployed&&(horizon||!!weights),
      senseEnabled:!!sense,gripSense:sense===true?params.gripSense:sense,
      horizonEnabled:horizon&&deployed&&(blend||!!weights),
      deltaEnabled:delta&&deployed&&!!weights,gripDelta:delta?weights:undefined,
      chainEnabled:chain&&deployed&&(delta||!!weights),gripChain:delta?params.gripChain:chain?weights:undefined,
      blendEnabled:blend&&deployed&&(chain||!!weights),gripBlend:chain?params.gripBlend:blend?weights:undefined,
      gripHorizon:blend?params.gripHorizon:horizon?weights:undefined,
      gripConditional:horizon?params.gripConditional:conditional?weights:undefined,
      gripEffect:conditional?params.gripEffect:effect&&deployed?weights:undefined,
      gripSettle:effect?params.gripSettle:settle&&deployed?weights:undefined,
      gripPhase:effect||settle?params.gripPhase:deployed?weights:undefined});
    if(weights&&!deployed){
      const Actor=delta?Delta:chain?Chain:blend?Blend:horizon?Horizon:conditional?Conditional:effect?Effect:settle?Settle:Phase;
      nav.grip=new Actor({...params.gripOnline,...params.gripLoad,...params.gripAdaptive,...params.gripWide,
        ...params.gripJoint,...params.gripReserve,...params.gripAxle,...params.gripMargin,
        ...(effect||settle?params.gripPhase:{}),...(effect?params.gripSettle:{}),...(conditional?params.gripEffect:{}),...(horizon?params.gripConditional:{}),...(blend?params.gripHorizon:{}),...(chain?params.gripBlend:{}),...(delta?params.gripChain:{}),...weights});
    }
    if(ablate)nav.grip[effect?'effectAblate':settle?'settleAblate':'phaseAblate']=ablate;
    const report=effect||settle&&weights;
    let window=0,on=0,changes=0,exitTicks=-1,postLoad=0,postN=0,last=null,rebound=0,exits=0;
    try {
      const {events,track,setDelta}=audit(M,sim,edges,force);
      const impulse=Array(effective?8:7).fill(0);
      wrapped.mj_step=(m,d)=>{
        M.mj_step(m,d);
        const u=sim.applied;
        setDelta([0,.4*u[2],0,0,.4*u[10],0]);
        track(m,d);
        if(traction&&(traction!=='region'||(d.qpos[0]>=enter&&d.qpos[0]<=exit-.1)))
          tractionStep(sim,impulse);
      };
      sim.state=()=>null;
      inspect?.(nav,sim);
      for(let i=0;i<10;i++)nav.step(sim);
      if(typeof mu==='number'){
        for(let i=0;i<sim.m.ngeom;i++){
          if(sim.m.geom_bodyid[i]===0||sim.wheels.includes(i))sim.m.geom_friction[3*i]=mu;
        }
      }
      let peak=0,state='timeout',ticks=0,entry=null,finish=null;
      let gain=0,sumCmd=0,countCmd=0,sumErr=0,prevLoad=null,variation=0,frontCapMs=0,rearCapMs=0;
      let frontNegMs=0,rearNegMs=0,reserveCost=0,errors=[];
      const at=(p,x,x0)=>.02*(ticks-(x-p)/(x-x0));
      const key=!deployed&&end<speed?JSON.stringify([speed,end,mu,low,high,offset,start,duration,route]):'';
      const stop=Math.floor(start/.02);
      if(key&&cache.has(key)){
        if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
        const prior=resume(sim,nav,events,cache.get(key));
        ({peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation,frontCapMs,rearCapMs,frontNegMs,rearNegMs,reserveCost,errors}=prior);
        if(traction)impulse.splice(0,impulse.length,...prior.impulse);
      }
      while(ticks<(deployed?2250:650)){
        if(typeof mu==='string')applyRoad(sim,mu,low,high,offset);
        if(key&&ticks===stop&&!cache.has(key))
          cache.set(key,checkpoint(sim,nav,events,{impulse,peak,ticks,entry,finish,gain,sumCmd,countCmd,sumErr,prevLoad,variation,frontCapMs,rearCapMs,frontNegMs,rearNegMs,reserveCost,errors}));
        if(fork&&nav.grip.conditionalAge%10===1){
          const point=checkpoint(sim,nav,events,null);
          const friction=sim.m.geom_friction.slice(),entryImpulse=impulse.slice();
          function restore(){
            impulse.splice(0,impulse.length,...entryImpulse);
            sim.m.geom_friction.set(friction);
            resume(sim,nav,events,point);
          }
          fork({ticks,sim,nav,events,edges,exit,course,restore,impulse,advance:j=>{
            if(j&&typeof mu==='string')applyRoad(sim,mu,low,high,offset);
            const command=speed+(end-speed)*Math.min(1,Math.max(0,((ticks+j)*.02-start)/duration));
            nav.step(sim,{speed:command});
            return command;
          }});
          restore();
        }
        const x0=sim.d.qpos[0];
        const command=speed+(end-speed)*Math.min(1,Math.max(0,(ticks*.02-start)/duration));
        if(entry!=null&&finish==null){sumCmd+=command;countCmd++}
        const pitchBefore=sim.pitch;
        nav.step(sim,{speed:command});
        if(report){
          const u=nav.grip;
          if(u.settleWindow)window++;
          if(u.settleActive)on++;
          if(u.settleChanged)changes++;
          if(u.settleExits>exits){exits++;exitTicks=ticks}
          if(exitTicks>=0&&ticks-exitTicks<10&&last!=null){
            postLoad+=Math.abs(u.share-last);
            postN++;
            if(u.settleActive){rebound++;exitTicks=-1}
          }
          last=u.share;
        }
        if(typeof log==='function')log(nav.grip,{x0,x:sim.d.qpos[0],usable:impulse[7],inside:x0>=enter&&sim.d.qpos[0]<=exit-.1,error:command-sim.d.qvel[0],pitch:sim.pitch});
        else if(log)log.push({pitch:Math.abs(pitchBefore),risk:nav.grip.phaseRisk,
          active:nav.grip.phaseWindow,next:Math.abs(sim.pitch),choice:nav.grip.phaseChoice});
        gain=Math.max(gain,nav.grip.gain||0);
        if(entry!=null&&finish==null){
          if(nav.grip.queue[2]>=4.99)frontCapMs+=20;
          if(nav.grip.queue[5]>=4.99)rearCapMs+=20;
          if(nav.grip.queue[2]<=-4.99)frontNegMs+=20;
          if(nav.grip.queue[5]<=-4.99)rearNegMs+=20;
          for(const j of [2,5])reserveCost+=Math.max(0,Math.abs(nav.grip.queue[j])-3.5)**2;
          errors.push(Math.abs(sim.d.qvel[0]-command));
          sumErr+=(sim.d.qvel[0]-command)**2;
          if(prevLoad!=null)variation+=Math.abs(nav.grip.share-prevLoad);
          prevLoad=nav.grip.share;
        }
        const x=sim.d.qpos[0];
        ticks++;
        if(entry===null&&x>=enter)entry=at(enter,x,x0);
        if(finish===null&&x>=exit)finish=at(exit,x,x0);
        peak=Math.max(peak,Math.abs(sim.pitch*180/Math.PI));
        if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9)){state='fallen';break}
        if(x<-2.4||Math.abs(sim.d.qpos[1])>course.width/2-.32){state='boundary';break}
        if(x>=exit+.10){state='finish';break}
      }
      const [edge,top]=[edges.at(-1).x,edges.at(-1).top];
      const passed=state==='finish'&&events.flat().every(e=>e.crossed)&&sim.wheels.every(w=>
        sim.d.geom_xpos[w*3]-sim.m.geom_size[w*3]>=edge&&sim.d.geom_xpos[w*3+2]>top);
      const actual=passed?(exit-enter)/(finish-entry):null;
      const active=events.filter(row=>row.every(e=>e.active&&e.crossed)).length;
      const edgeImpulse=sum(events.flat().map(e=>e.upward));
      const activeImpulse=sum(events.filter(row=>row.every(e=>e.active&&e.crossed)).flat().map(e=>e.upward));
      const stages=events.map(row=>({active:row.every(e=>e.active&&e.crossed),upwardNs:round(sum(row.map(e=>e.upward)))}));
      errors.sort((a,b)=>a-b);
      const q=(errors.length-1)*.95;
      const p95=countCmd?round(errors[Math.floor(q)]*(1-(q%1))+errors[Math.ceil(q)]*(q%1)):null;
      const u=nav.grip;
      const recovery=report?{window,on,changes,exits,entries:u.settleEntries,forced:u.settleForced,
        reentries:u.settleReentries,rebound,postLoad:round(postLoad),postN}:null;
      return {...(traction?{traction:impulse}:{}),...(report?{recovery}:{}),...(mode==='screen'?{entryFeatures:settle?u.settleEntry:u.phaseEntry}:{}),stages,frontCapMs,rearCapMs,frontNegMs,rearNegMs,p95,reserveCost:round(reserveCost),
        rmse:countCmd?round(Math.sqrt(sumErr/countCmd)):null,loadTV:round(variation),
        shift:nav.grip.shift||0,gain:round(gain),
        air:events.map(row=>[row[0].maxAir,row[2].maxAir]),
        edgeNs:events.map(row=>[round(row[0].upward),round(row[2].upward)]),
        passed,state,ticks,active,activeNs:round(activeImpulse),peak:round(peak),
        speedOK:passed&&Math.abs(actual/(end===speed?speed:sumCmd/countCmd)-1)<=.1,
        actual:passed?round(actual):null,upwardNs:round(edgeImpulse),adjust:nav.grip.active};
    }finally{sim.dispose();force.delete()}
  }

  return {run,params,Navigator};
}

const round=v=>v==null?null:Math.round(v*10000)/10000;
const sum=a=>a.reduce((x,y)=>x+y,0);
const rounded=a=>a.length?round(sum(a)/a.length):null;
// Use the full denominator for success and active counts. Continuous values
// average successful runs only. compare() also reports paired successes and
// the contact impulse over exactly the same successful, active risers.
function groupSummary(rows,key){
 const ok=rows.filter(r=>r[key].passed).map(r=>r[key]);
 const active=sum(ok.map(r=>r.active));
 return {n:rows.length,passed:ok.length,speedOK:ok.filter(r=>r.speedOK).length,active,
   allActive:ok.filter(r=>r.active===4).length,upwardNs:rounded(ok.map(r=>r.upwardNs)),
   frontNegMs:rounded(ok.map(r=>r.frontNegMs)),rearNegMs:rounded(ok.map(r=>r.rearNegMs)),p95:rounded(ok.map(r=>r.p95)),reserveCost:rounded(ok.map(r=>r.reserveCost)),
   frontCapMs:rounded(ok.map(r=>r.frontCapMs)),rearCapMs:rounded(ok.map(r=>r.rearCapMs)),rmse:rounded(ok.map(r=>r.rmse)),loadTV:rounded(ok.map(r=>r.loadTV)),activeNs:active?round(sum(ok.map(r=>r.activeNs))/active):null,peak:rounded(ok.map(r=>r.peak))};
}
export function compare(rows,names=['phase','settle']){
 const ok=rows.filter(r=>names.every(k=>r[k].passed));
 const matched=ok.flatMap(r=>[0,1,2,3].flatMap(j=>names.every(k=>r[k].stages[j].active)?[names.map(k=>r[k].stages[j].upwardNs)]:[]));
 const summary={};
 for(const [i,k] of names.entries()){
   summary[k]={...groupSummary(rows,k),matched:groupSummary(ok,k),
    sharedActive:matched.length,sharedMeanNs:rounded(matched.map(u=>u[i]))};
 }
 if(names.length===2){
    const [a,b]=names;
    summary.fixed=rows.flatMap((r,i)=>!r[a].passed&&r[b].passed?[i]:[]);
    summary.lost=rows.flatMap((r,i)=>r[a].passed&&!r[b].passed?[i]:[]);
    summary.failed=rows.flatMap((r,i)=>!r[b].passed?[i]:[]);
 }
 return summary;
}
// Resample complete command curves, preserving the paired outcomes on
// the four surfaces and the common-success denominator for velocity.
export function intervals(rows,previous="phase",current="settle"){
 const seed=449211,draws=5000;
 let state=seed;
 const batches=[];
 for(let i=0;i<rows.length;i+=4){
   const group=rows.slice(i,i+4);
   assert.deepEqual(group.map(r=>r.mu),[null,group[0].low,'smooth','patch']);
   for(const field of ['speed','end','start','duration','low','high','offset'])
      assert.ok(group.every(c=>c[field]===group[0][field]));
   const common=group.filter(c=>c[previous].passed&&c[current].passed);
   const same=common.flatMap(c=>c[previous].stages.flatMap((s,j)=>{
     const next=c[current].stages[j];
     return s.active&&next.active?[next.upwardNs-s.upwardNs]:[];
   }));
   batches.push([sum(group.map(c=>c[current].passed-c[previous].passed)),
      sum(group.map(c=>(c[current].passed&&c[current].active===4)-(c[previous].passed&&c[previous].active===4))),
      sum(common.map(c=>c[current].rmse-c[previous].rmse)),common.length,
      sum(common.map(c=>c[current].upwardNs-c[previous].upwardNs)),sum(same),same.length]);
 }
 const distribution=[[],[],[],[],[]],m=batches.length;
 for(let t=0;t<draws;t++){
    const a=Array(7).fill(0);
    for(let j=0;j<m;j++){
      state=(Math.imul(1664525,state)+1013904223)>>>0;
      const r=batches[Math.floor(m*state/4294967296)];
      for(let k=0;k<a.length;k++)a[k]+=r[k];
    }
    for(let k=0;k<2;k++)distribution[k].push(100*a[k]/rows.length);
    if(a[3]){
      distribution[2].push(a[2]/a[3]);
      distribution[3].push(a[4]/a[3]);
    }
    if(a[6])distribution[4].push(a[5]/a[6]);
 }
 const ci=values=>{
   values.sort((a,b)=>a-b);
   return [.025,.975].map(q=>round(values[Math.floor(values.length*q)]));
 };
 return {seed,draws,curves:m,passedPP:ci(distribution[0]),allActivePP:ci(distribution[1]),
    commonRMSE:ci(distribution[2]),commonNs:ci(distribution[3]),sharedMeanNs:ci(distribution[4])};
}

export function recoveryStats(rows,key){
 const episodes=rows.map(c=>c[key].recovery);
 const keys=['window','on','changes','exits','entries','reentries','rebound','postN','forced'];
 for(const d of episodes){
   assert.ok(keys.every(k=>Number.isInteger(d[k])&&d[k]>=0));
   assert.ok(d.entries>=d.reentries&&d.entries>=d.exits+d.forced&&d.entries<=d.exits+d.forced+1);
   assert.ok(d.on<=d.window&&d.changes<=d.window);
 }
 const totals=Object.fromEntries(keys.map(k=>[k,sum(episodes.map(t=>t[k]))]));
 const count=k=>episodes.filter(t=>t[k]>0).length;
 return {...totals,entered:count('entries'),reentered:count('reentries'),exited:count('exits'),changed:count('changes'),
  postChange:totals.postN?round(sum(episodes.map(t=>t.postLoad))/totals.postN):null};
}
