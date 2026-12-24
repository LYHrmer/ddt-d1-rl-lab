// Browser-local simulation: the driver gets only proprioception and sparse optical returns.
import {loadMuJoCo,loadRobot,makeXML,Physics} from './drive_wasm.js';
import {Pilot} from './drive_policy.js?v=5b14306c0e6f';

let assets, sim, actor, state, route, lastTime, carry=0, terminal='', started=false;
const deg=180/Math.PI;
export async function config(){
  assets=await Promise.all([loadMuJoCo('./mujoco'),loadRobot(),
    fetch('./controller.json').then(r=>{if(!r.ok)throw Error('找不到策略权重');return r.json()})]);
  return {dt:.02,courses:assets[2].courses.map(({id,name})=>({id,name}))};
}

export async function drive({course,speed=0,turn=0,stop,reset,paused}){
  const [M,robot,params]=assets;
  const now=performance.now();
  const fresh=!sim || course!==route.id || reset;
  if(fresh){
    const spec=params.courses.find(x=>x.id===course);
    if(!spec)throw Error('找不到地形');
    if(sim)sim.dispose();
    sim=null;
    route=spec;
    sim=new Physics(M,makeXML(robot,spec));
    // Course layout is used only by the physical world and by the view.
    const {courses,...weights}=params;
    actor=new Pilot(weights);
    for(let i=0;i<10;i++) state=sim.step(actor.act(sim.observe(0),0,0));
    started=false; terminal=''; carry=0; lastTime=now;
  }
  if(terminal || paused || stop || fresh || now-lastTime>450) speed=turn=0;
  started ||= !!(turn || speed);
  // Hold the settled initial state until the first input.
  carry=paused || !started ? 0 : Math.min(80,carry+now-lastTime);
  lastTime=now;
  while(carry>=20 && !terminal){
    const obs=sim.observe(Math.max(0,speed));
    state=sim.step(actor.act(obs,speed,turn));
    carry-=20;
    if(Math.cos(state.roll)*Math.cos(state.pitch)<Math.cos(.9))terminal='fallen';
    else if(state.x < -2.4 || state.x > 19.2 || Math.abs(state.y)>route.width/2-.32)terminal='finish';
  }
  const {x,y,z,pitch,roll,yaw,bodies,tick}=state;
  return {course,x,y,z,bodies,t:(tick-10)*.02,target:speed,turn,speed:state.speed,
    pitch:pitch*deg,roll:roll*deg,yaw:yaw*deg,front:actor.last[1]<-.05,rear:actor.last[4]<-.05,
    status:terminal||(paused?'paused':speed||turn?'driving':started?'stopped':'ready'),
    grid:actor.grid,profile:route.profile,width:route.width,dx:.025,dy:.05};
}
