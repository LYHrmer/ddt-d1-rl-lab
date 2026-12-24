// node d1_mac/test_jump_physics.mjs SITE — actuator-level native/WASM parity.
// The test supplies an explicit 20 ms frame number, independently of the UI.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const site=resolve(process.argv[2]||'.mac-cache/site');
const moduleURL=f=>pathToFileURL(resolve(site,f)).href;
const {Navigator}=await import(moduleURL('drive_adapter.js'));
const {Physics,loadMuJoCo,makeXML}=await import(moduleURL('drive_wasm.js'));
const M=await loadMuJoCo('./mujoco');
const robot=readFileSync('.d1-mjcf/robot.xml','utf8');
const params=JSON.parse(readFileSync(resolve(site,'controller.json'),'utf8'));
const hub=params.courses.find(x=>x.id==='nav_hub');
const [bar]=params.navChallenges.nav_hub.jump;
assert.deepEqual(bar,{kind:'hurdle',x:2.5,y:0,z:.025,hx:.02,hy:.82,hz:.025});
const model=makeXML(robot,{...hub,boxes:[...hub.boxes,bar]});
const rows=JSON.parse(execFileSync(process.env.PYTHON||'.venv_mac/bin/python',
  ['-m','d1_mac.test_jump_physics','--pairs']));

for(const row of rows){
  const sim=new Physics(M,model,20,true);
  try{
    const actor=new Navigator(params,'nav');
    let state;
    for(let j=0;j<10;j++)state=actor.step(sim);
    let launch=null,frame=null,triggerM,z0,startX;
    let longest=0,streak=0,flightM=0,wheelPeakM=0,bodyRiseM=0,peakPitchDeg=0;
    const advance=sim.step.bind(sim),check=sim.checkBarriers.bind(sim);
    sim.step=action=>advance({...action,jumpFrame:frame});
    sim.checkBarriers=()=>{
      check();
      if(launch===null)return;
      const {d}=sim;
      if(!d.ncon){
        if(!streak)startX=d.qpos[0];
        if(++streak>longest){
          longest=streak;
          flightM=d.qpos[0]-startX;
        }
      }else streak=0;
      const bottoms=sim.wheels.map(i=>{
        const a=Math.abs(d.geom_xmat[9*i+8]),[radius,halfWidth]=sim.geometry[i].size;
        return d.geom_xpos[3*i+2]-radius*Math.sqrt(Math.max(0,1-a*a))-halfWidth*a;
      });
      wheelPeakM=Math.max(wheelPeakM,Math.min(...bottoms));
      bodyRiseM=Math.max(bodyRiseM,d.qpos[2]-z0);
      peakPitchDeg=Math.max(peakPitchDeg,Math.abs(sim.pitch)*180/Math.PI);
    };
    for(let i=0;i<240;i++){
      if(launch===null&&bar.x-state.x<=.740){
        launch=i;
        triggerM=bar.x-state.x;
        z0=state.z;
      }
      frame=row.jump&&launch!==null?i-launch:null;
      state=actor.step(sim,{speed:row.commandMps});
      if(sim.obstacleHit||(launch!==null&&i-launch>=76))break;
    }
    assert.notEqual(launch,null);
    assert.equal(sim.obstacleHit,!row.jump);
    assert.equal(row.result,sim.obstacleHit?'collision':'passed');
    const actual={triggerM,flightS:longest*.002,flightM,wheelPeakM,bodyRiseM,
                  peakPitchDeg,endX:state.x,endZ:state.z};
    for(const [key,value] of Object.entries(actual)){
      assert.ok(Math.abs(row[key]-value)<.001,key+' mismatch '+row[key]+' vs '+value);
    }
    if(row.jump){
      assert.ok(actual.flightS>.25&&flightM>.40&&wheelPeakM>.15);
      assert.ok(peakPitchDeg<5&&state.x>3.6&&Math.abs(state.z-.447)<.005);
    }
  }finally{sim.dispose()}
}
console.log('PASS',rows.length,'native/WASM jump and no-jump trials, flight and landing');
