// Validate the static site's real 50 Hz leg commands on the D1 free base.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const dir=resolve(process.argv[2]||'.mac-cache/site');
const file=f=>readFileSync(resolve(dir,f),'utf8');
const local=f=>import(pathToFileURL(resolve(dir,f)).href);
const {loadMuJoCo,makeXML,Physics}=await local('drive_wasm.js');
const {SideStep}=await local('drive_adapter.js');
const {Pilot}=await local('drive_policy.js');
const {courses,...weights}=JSON.parse(file('controller.json'));
const M=await loadMuJoCo('./mujoco');
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const sim=new Physics(M,makeXML(xml,courses.find(c=>c.id==='flat')));
const examples=[];
try{
  for(const direction of [1,-1]){
    sim.reset();
    const gait=new SideStep();
    let actor=new Pilot(weights),s;
    for(let i=0;i<10;i++)s=sim.step(actor.act(sim.observe(0),0,0));
    const heights=[0,0,0,0],start=s.x;
    let peakYaw=0,peakRoll=0,rest;
    for(let i=0;i<200;i++){
      const legs=gait.step(i<150?direction:0);
      if(legs && !gait.level)actor=new Pilot(weights);
      s=sim.step(legs?{legs}:actor.act(sim.observe(0),0,0));
      if(legs)for(let j=0;j<4;j++)assert.equal(Math.abs(sim.last[4*j+3]),0);
      peakYaw=Math.max(peakYaw,Math.abs(s.yaw)*180/Math.PI);
      peakRoll=Math.max(peakRoll,Math.abs(s.roll)*180/Math.PI);
      sim.wheels.forEach((w,j)=>{
        const a=Math.abs(sim.d.geom_xmat[9*w+8]);
        const z=sim.d.geom_xpos[3*w+2]-.087*Math.sqrt(Math.max(0,1-a*a))-.02*a;
        heights[j]=Math.max(heights[j],z);
      });
      if(i===189)rest=s.y;
    }
    const row={direction,dx:s.x-start,y:s.y,yaw:s.yaw*180/Math.PI,peakYaw,peakRoll,heights,drift:Math.abs(rest-s.y)};
    examples.push(row);
    assert.ok(s.y*direction>.28 && Math.abs(row.dx)<.08 && peakYaw<5 && peakRoll<7 &&
      Math.min(...heights)>.01 && row.drift<.01 && !gait.level,JSON.stringify(row));
  }
  assert.throws(()=>sim.step({legs:[NaN]}));
  console.log(JSON.stringify(examples,null,2));
}finally{sim.dispose()}
