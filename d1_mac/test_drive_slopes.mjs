// Public-client ramp regression. The test, never the policy, knows the route.
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
import {policy,configure,auditDriver} from './test_sense_driver.mjs';

const folder=resolve(process.argv[2]||'.mac-cache/site');
const load=file=>import(pathToFileURL(resolve(folder,file)).href);
const {loadMuJoCo,makeXML,Physics}=await load('drive_wasm.js');
const {Pilot,Navigator}=await load(policy?'drive_adapter.js':process.argv[3]?resolve(process.argv[3]):'drive_policy.js');
const {courses,...weights}=JSON.parse(readFileSync(resolve(folder,'controller.json')));
const raw=readFileSync('.d1-mjcf/robot.xml','utf8');
const M=await loadMuJoCo('./mujoco');
const observations=[];
for(const route of courses){
  if(!['slope','slope_inv'].includes(route.id))continue;
  const sim=new Physics(M,makeXML(raw,route));
  try {
    for(const v of [.45,.50,.55,.60,.65,.70,.75,.80]){
      sim.reset();
      const pilot=policy?new Navigator(configure(weights)):new Pilot(weights);
      let entry=null,exit=null,state,peak=0,top=0;
      for(let i=0;i<10+Math.ceil(50*(7.5/v+3));i++){
        const cmd=i<10?0:v,x=sim.d.qpos[0];
        state=policy?pilot.step(sim,{speed:cmd}):sim.step(pilot.act(sim.observe(cmd),cmd,0));
        const at=y=>state.time-.02*(state.x-y)/(state.x-x);
        if(state.x>=1.5&&entry===null)entry=at(1.5);
        if(state.x>=6.5&&exit===null)exit=at(6.5);
        peak=Math.max(peak,Math.abs(state.pitch));
        top=Math.max(top,state.speed);
        if(Math.cos(state.pitch)*Math.cos(state.roll)<Math.cos(.9)||state.x>=7.5)break;
      }
      const passed=state.x>=7.5 && exit!==null && peak<.9;
      const actual=passed?5/(exit-entry):null;
      observations.push({route:route.id,v,passed,actual,speedOK:passed&&Math.abs(actual/v-1)<=.1,
                         peakSpeed:top,pitchDeg:peak*180/Math.PI,endX:state.x,
                         ...(policy?auditDriver(pilot):{})});
    }
  }finally{sim.dispose()}
}
assert.equal(observations.length,16);
console.log(JSON.stringify({trials:observations.length,passed:observations.filter(r=>r.passed).length,
                            within10:observations.filter(r=>r.speedOK).length,observations},null,2));
