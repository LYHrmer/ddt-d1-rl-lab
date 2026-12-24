// Browser-local simulation: the driver gets only proprioception and sparse optical returns.
import {loadMuJoCo,loadRobot,makeXML,Physics} from './drive_wasm.js?v=f83cf2b6840d';
import {Pilot} from './drive_policy.js?v=f83cf2b6840d';

let gait, assets, sim, actor, state, route, lastTime, carry=0, terminal='', started=false;
const deg=180/Math.PI;
// Same 50 Hz flat-ground lateral pace as sidestep.py. Wheel targets are zero.
export class SideStep {
  level=0;
  phase=0;
  direction=0;
  swing=false;
  step(request){
    const sign=Math.sign(request);
    if(!this.level){
      if(!sign)return null;
      this.phase=0; this.direction=sign;
    }
    this.level=sign===this.direction?Math.min(12,this.level+1):this.level-1;
    const scale=this.level/12, pair=[];
    this.swing=false;
    for(const side of [1,-1]){
      const angle=this.phase+(side===this.direction?0:Math.PI);
      const hip=-.045*this.direction*Math.cos(angle+.65)*scale;
      const calf=.8*hip*side-.16*Math.max(0,Math.sin(angle))**1.5*scale;
      this.swing ||= calf<-.05;
      pair.push(hip,-.53*calf,calf);
    }
    this.phase=(this.phase+2*Math.PI*3*.02)%(2*Math.PI);
    return pair.concat(pair);
  }
}
export async function config(){
  assets=await Promise.all([loadMuJoCo('./mujoco'),loadRobot(),
    fetch('./controller.json').then(r=>{if(!r.ok)throw Error('找不到策略权重');return r.json()})]);
  return {dt:.02,courses:assets[2].courses.map(({id,name})=>({id,name}))};
}

export async function drive({course,speed=0,turn=0,side=0,stop,reset,paused}){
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
    gait=new SideStep();
    for(let i=0;i<10;i++) state=sim.step(actor.act(sim.observe(0),0,0));
    started=false; terminal=''; carry=0; lastTime=now;
  }
  if(terminal || paused || stop || fresh || now-lastTime>450) side=speed=turn=0;
  if(side)speed=turn=0;
  started ||= !!(turn || speed || side);
  // Hold the settled initial state until the first input.
  carry=paused || !started ? 0 : Math.min(80,carry+now-lastTime);
  lastTime=now;
  while(carry>=20 && !terminal){
    const legs=gait.step(side);
    if(legs){
      // Retire straight-line terrain tracks before driving in a new lane.
      if(!gait.level)actor=new Pilot(actor.p);
      state=sim.step({legs});
    }else{
      state=sim.step(actor.act(sim.observe(Math.max(0,speed)),speed,turn));
    }
    carry-=20;
    if(Math.cos(state.roll)*Math.cos(state.pitch)<Math.cos(.9))terminal='fallen';
    else if(state.x < -2.4 || state.x > 19.2 || Math.abs(state.y)>route.width/2-.32)terminal='finish';
  }
  const {x,y,z,pitch,roll,yaw,bodies,tick}=state;
  return {course,x,y,z,bodies,t:(tick-10)*.02,target:speed,turn,side,stepping:!!gait.level,speed:state.speed,
    pitch:pitch*deg,roll:roll*deg,yaw:yaw*deg,
    front:gait.level?gait.swing:actor.last[1]<-.05,rear:gait.level?gait.swing:actor.last[4]<-.05,
    status:terminal||(paused?'paused':speed||turn||side||gait.level?'driving':started?'stopped':'ready'),
    grid:gait.level?Array(2560).fill(null):actor.grid,profile:route.profile,width:route.width,dx:.025,dy:.05};
}
