// Shared native/WASM audit. Commands are held for three 20 ms control ticks.
// Each destination is a separate trial, starting from the same reset pose.
import assert from 'node:assert/strict';
import {makePlanner,floorBounds,navMethods} from './nav_planner.js';
import {hubDestinations,navTerrainNames} from './nav_map.js';
import {PointNavigator} from './nav_control.js';

// Fixed before training. All five continuous goals are occluded from the
// starting pose, with at least 1.4 m free space at the destination.
const novelDestinations={
  N1:{x:14.32,y:10.21},N2:{x:25.37,y:-14.86},N3:{x:38.35,y:15.18},
  N4:{x:53.50,y:-4.27},N5:{x:57.84,y:18.58}
};
const learned=['qlearn','sarsa'];
const point=r=>({x:r.x,y:r.y});

export async function auditHub(reset,step){
  const rows=[],floorKinds=new Set();
  const samples=process.argv.includes('--floors');
  const novel=process.argv.includes('--novel'),rlOnly=process.argv.includes('--rl-only');
  assert.ok(!(novel&&samples),'Choose --novel or --floors');
  const methods=rlOnly?learned:Object.keys(navMethods);
  const goals=novel?novelDestinations:hubDestinations;
  const targets=samples?Object.keys(navTerrainNames):Object.keys(goals).filter(k=>k!=='home');
  let planner;
  for(const method of methods){
    assert.ok(Object.hasOwn(navMethods,method),'Missing planner '+method);
    for(const label of targets){
      let r=await reset();
      planner??=makePlanner(r.boxes,floorBounds(r),r.surfaces);
      const goal=samples?planner.sampleGoal(r,label,method):goals[label];
      assert.ok(goal,method+' cannot find a demonstration of '+label);
      const start=point(r);
      if(novel)assert.ok(planner.clearance(goal)>1.4&&!planner.visible(start,goal),label);
      const nav=new PointNavigator(planner,method);
      assert.ok(nav.select(r,goal),method+' '+label);
      const {length,expanded,kinds,learnedSteps}=nav.result;
      if(learned.includes(method))assert.ok(Number.isInteger(learnedSteps)&&learnedSteps>=0,
        method+' '+label+' missing learnedSteps');
      const plannedPath=nav.path.map(point);
      assert.deepEqual(plannedPath[0],start);
      assert.deepEqual(plannedPath.at(-1),goal);
      for(let i=1;i<nav.path.length;i++)assert.ok(planner.visible(nav.path[i-1],nav.path[i]));
      let clearance=Infinity,peak=0,travel=0;
      const floors=new Set(),trace=[];
      // Decimate the measured pose to one sample per 0.6 s, plus the final pose.
      const sample=()=>[+r.t.toFixed(3),+r.x.toFixed(4),+r.y.toFixed(4)];
      for(let i=0;i<3000&&nav.active;i++){
        if(novel&&i%10===0)trace.push(sample());
        clearance=Math.min(clearance,planner.clearance(r));
        peak=Math.max(peak,Math.abs(r.pitch));
        const floor=nav.floorAt(r);
        if(floor?.gap===0){floors.add(floor.kind);floorKinds.add(floor.kind)}
        const cmd=nav.step(r);
        if(nav.active){
          const prev=r;
          r=await step(cmd);
          travel+=Math.hypot(r.x-prev.x,r.y-prev.y);
        }
      }
      if(novel&&trace.at(-1)?.[0]!==sample()[0])trace.push(sample());
      const err=Math.hypot(r.x-goal.x,r.y-goal.y);
      const row={method,label,state:nav.state,planned:+length.toFixed(2),expanded,kinds,seconds:+r.t.toFixed(2),
        error:+err.toFixed(4),clearance:+clearance.toFixed(4),peakPitch:+peak.toFixed(2),
        crossed:[...floors],travel:+travel.toFixed(2),replans:nav.replans,
        start,goal,end:point(r),learnedSteps,
        ...(novel?{plannedPath,trace}:{})};
      console.log(JSON.stringify(row));
      rows.push(row);
    }
  }
  assert.equal(rows.length,targets.length*methods.length);
  for(const r of rows){
    const message=r.method+' '+r.label+' state='+r.state+' error='+r.error+' clearance='+r.clearance;
    assert.equal(r.state,'arrived',message);
    if(samples)assert.ok(r.crossed.includes(r.label),message);
    assert.ok(r.error<=.15&&r.clearance>planner.radius,message);
  }
  if(samples||(!novel&&!rlOnly))assert.equal(floorKinds.size,Object.keys(navTerrainNames).length);
}
