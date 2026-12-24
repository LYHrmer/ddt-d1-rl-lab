// Shared native/WASM audit. Commands are held for three 20 ms control ticks.
// Every planner gets the same reset state and the same five destinations.
import assert from 'node:assert/strict';
import {makePlanner,floorBounds,navMethods} from './nav_planner.js';
import {hubDestinations,navTerrainNames} from './nav_map.js';
import {PointNavigator} from './nav_control.js';

export async function auditHub(reset,step){
  const rows=[],floorKinds=new Set();
  const samples=process.argv.includes('--floors');
  const targets=samples?Object.keys(navTerrainNames):Object.keys(hubDestinations).filter(k=>k!=='home');
  let planner;
  for(const method of Object.keys(navMethods)){
    for(const label of targets){
      let r=await reset();
      planner??=makePlanner(r.boxes,floorBounds(r),r.surfaces);
      const goal=samples?planner.sampleGoal(r,label,method):hubDestinations[label];
      assert.ok(goal,method+' cannot find a demonstration of '+label);
      const nav=new PointNavigator(planner,method);
      assert.ok(nav.select(r,goal),method+' '+label);
      const {length,expanded,kinds}=nav.result;
      for(let i=1;i<nav.path.length;i++)assert.ok(planner.visible(nav.path[i-1],nav.path[i]));
      let clearance=Infinity,peak=0,travel=0;
      const floors=new Set();
      for(let i=0;i<3000&&nav.active;i++){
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
      const err=Math.hypot(r.x-goal.x,r.y-goal.y);
      const row={method,label,state:nav.state,planned:+length.toFixed(2),expanded,kinds,seconds:+r.t.toFixed(2),
        error:+err.toFixed(4),clearance:+clearance.toFixed(4),peakPitch:+peak.toFixed(2),
        crossed:[...floors],travel:+travel.toFixed(2),replans:nav.replans};
      console.log(JSON.stringify(row));
      rows.push(row);
    }
  }
  assert.equal(rows.length,targets.length*Object.keys(navMethods).length);
  for(const r of rows){
    assert.equal(r.state,'arrived',JSON.stringify(r));
    if(samples)assert.ok(r.crossed.includes(r.label),JSON.stringify(r));
    assert.ok(r.error<=.15&&r.clearance>planner.radius,JSON.stringify(r));
  }
  assert.equal(floorKinds.size,Object.keys(navTerrainNames).length);
}
