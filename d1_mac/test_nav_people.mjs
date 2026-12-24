// node d1_mac/test_nav_people.mjs SITE [--native] [--seeds=42,106] [--goal=4.8,0]
// [--case=walk|group|blind|social|rush|dense|peak|rear|all] [--mode=people|density|front|guard|motion|ppo|classic]
// [--no-react] [--dt=60] [--trace] [--strict]
// --no-react keeps the same initial people and disables their response to D1.
// --mode=guard keeps the people planner and speed cap but disables PPO actions.
// --mode=front runs density with every valid rear range masked to 3 m.
// --case=rear tests the retreat lane separately. --case=all retains the seven original scenes.
import assert from 'node:assert/strict';
import {PeoplePilot} from './nav_motion.js';
import {runTrials} from './test_nav_motion.mjs';

const round=x=>+x.toFixed(4);
const mean=(sum,n)=>n?round(sum/n):null;
const gap=(r,b)=>Math.hypot(r.x-b.x,r.y-b.y)-b.hx; // cylinder radius

// Offset from the original A* polyline, including for a user-supplied goal.
function offset(r,path){
  let best=Math.hypot(r.x-path[0].x,r.y-path[0].y);
  for(let i=1;i<path.length;i++){
    const a=path[i-1],dx=path[i].x-a.x,dy=path[i].y-a.y;
    const t=Math.min(1,Math.max(0,((r.x-a.x)*dx+(r.y-a.y)*dy)/(dx*dx+dy*dy||1)));
    best=Math.min(best,Math.hypot(r.x-a.x-t*dx,r.y-a.y-t*dy));
  }
  return best;
}

// Evaluator only. Neither the policy nor the route planner receives this state.
export function trackPeople(path,goal,dt,peopleReact,guard=false){
  let maxDetour=0,count,started=false,pedYieldSeconds=0;
  let slow=0,slowed=false,hold=0,pending=0,robotYieldSeconds=0;
  let minForwardCmd=Infinity,backupCmdSeconds=0,backupSeconds=0,backupMeters=0;
  let protectSeconds=0,peakNearby=0,riskSamples=0;
  let densitySum=0,riskSum=0,peakDensity=0,peakRisk=0;
  let highRiskSum=0,highRiskSamples=0,lowRiskSum=0,lowRiskSamples=0;
  const yielding=new Set(),history=[];
  return {
    observe(movers,r){
      count??=movers.length;
      assert.ok(count>0&&movers.length===count);
      assert.ok(movers.every(b=>b.kind==='person'&&b.hx===b.hy&&typeof b.yielding==='boolean'&&
        (!b.yielding||(peopleReact&&b.interactive))&&(peopleReact||!b.interactive)));
      maxDetour=Math.max(maxDetour,offset(r,path));
      return Math.min(...movers.map(b=>gap(r,b)));
    },
    measure(movers,r,cmd,nearest,diagnostics={}){
      // Separate requested and observed reverse travel. The latter may also
      // include slip. Ignore speed fluctuations within 5 cm/s of zero.
      minForwardCmd=Math.min(minForwardCmd,cmd.speed);
      if(cmd.speed<-.05)backupCmdSeconds+=dt;
      if(r.speed<-.05){backupSeconds+=dt;backupMeters-=r.speed*dt}
      // Count each actor once, and total person-seconds separately.
      movers.forEach((b,i)=>{
        if(b.yielding){yielding.add(i);pedYieldSeconds+=dt}
      });
      const speed=Math.hypot(r.speed,r.lateral_speed),request=Math.hypot(cmd.speed,cmd.vy);
      const dx=goal.x-r.x,dy=goal.y-r.y,away=Math.hypot(dx,dy)>1;
      // Exclude goal braking. Count centre-to-centre distances only for
      // evaluation. Density and risk come solely from the controller.
      if(away){
        if(diagnostics.protecting)protectSeconds+=dt;
        const nearby=movers.filter(b=>Math.hypot(b.x-r.x,b.y-r.y)<=2.5).length;
        peakNearby=Math.max(peakNearby,nearby);
        if('risk' in diagnostics){
          const {density,risk}=diagnostics;
          assert.ok([density,risk].every(x=>Number.isFinite(x)&&x>=0&&x<=1),'Invalid density or risk');
          riskSamples++;
          peakDensity=Math.max(peakDensity,density);
          peakRisk=Math.max(peakRisk,risk);
          densitySum+=density;
          riskSum+=risk;
          // Stops and reverse commands contribute zero forward speed and
          // remain in the denominator. An empty bin has no mean.
          const forward=Math.max(0,cmd.speed);
          if(risk>=.5){highRiskSum+=forward;highRiskSamples++}
          if(risk<.15){lowRiskSum+=forward;lowRiskSamples++}
        }
      }
      if(speed>.25)started=true;
      // A sustained decrease in BOTH observed and commanded planar speed
      // relative to the same sample in the last 1.5 s. Omit final braking.
      while(history.length&&r.t-history[0].t>1.5)history.shift();
      const reducing=away&&nearest<=2.2&&history.some(p=>p.speed-speed>=.15&&p.request-request>=.15);
      slow=reducing?slow+dt:0;
      if(slow>=.12-1e-8)slowed=true;
      history.push({t:r.t,speed,request});

      // Require a non-yielding pedestrian moving towards D1 from ahead.
      // A hold counts only after D1 starts moving again. A stall, an
      // interaction in which a pedestrian steps aside, or a small forward
      // command combined with a fast sidestep cannot count by itself.
      const conflict=movers.every(b=>!b.yielding)&&movers.some(b=>{
        const x=b.x-r.x,y=b.y-r.y;
        return gap(r,b)<=1.8&&x*dx+y*dy>0&&x*b.vx+y*b.vy<-.05;
      });
      if(started&&away&&conflict&&speed<=.20&&request<=.20)hold+=dt;
      else{
        if(hold>=.24-1e-8)pending+=hold;
        hold=0;
      }
      if(speed>.25&&request>.25){robotYieldSeconds+=pending;pending=0}
    },
    results(){
      return {...(guard?{mode:'guard'}:{}),peopleReact,personCount:count,slowed,maxDetour:round(maxDetour),
        peakNearby,protectSeconds:round(protectSeconds),riskSamples,
        peakDensity:riskSamples?round(peakDensity):null,meanDensity:mean(densitySum,riskSamples),
        peakRisk:riskSamples?round(peakRisk):null,meanRisk:mean(riskSum,riskSamples),
        highRiskCmd:mean(highRiskSum,highRiskSamples),highRiskSamples,
        lowRiskCmd:mean(lowRiskSum,lowRiskSamples),lowRiskSamples,
        minForwardCmd:Number.isFinite(minForwardCmd)?round(minForwardCmd):null,
        backupCmdSeconds:round(backupCmdSeconds),backupSeconds:round(backupSeconds),backupMeters:round(backupMeters),
        robotYield:robotYieldSeconds>0,robotYieldSeconds:round(robotYieldSeconds),
        pedYieldCount:yielding.size,pedYieldSeconds:round(pedYieldSeconds)};
    }
  };
}

async function main(){
  const cases=['walk','group','blind','social','rush'],extra=['dense','peak'],separate=['rear'];
  const i=process.argv.findIndex((s,j)=>s==='--mode=guard'||(s==='guard'&&process.argv[j-1]==='--mode'));
  if(i<0)return runTrials(cases,trackPeople,extra,separate);
  assert.equal(process.argv.filter(s=>s==='--mode'||s.startsWith('--mode=')).length,1,'Choose one mode');
  // Test process only. Keep PointNavigator in people mode so that A* line of
  // sight shortcuts and the corridor calculation are identical. Forcing the
  // existing zero-mix branch also preserves the real invalid-frame brake and
  // speed cap without duplicating or hard-coding the policy's current limits.
  const arg=process.argv[i],observe=PeoplePilot.prototype.observe;
  try{
    process.argv[i]=arg.replace('guard','people');
    PeoplePilot.prototype.observe=function(...args){
      const obs=observe.apply(this,args);
      this.mix=0;
      return obs;
    };
    await runTrials(cases,(...args)=>trackPeople(...args,true),extra,separate);
  }finally{
    PeoplePilot.prototype.observe=observe;
    process.argv[i]=arg;
  }
}
if(import.meta.main)await main();
