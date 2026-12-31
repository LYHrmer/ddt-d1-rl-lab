import {ForgeSession} from './forge_driver.js?v=03d0d88caf6f';
let forgeSession;
import {EchoSession} from './echo_driver.js?v=03d0d88caf6f';
let echoSession;
import {NovaSession} from './nova_driver.js?v=03d0d88caf6f';
let novaSession;
import {ApexSession} from './apex_driver.js?v=03d0d88caf6f';
let apexSession;
import {KiteSession} from './kite_driver.js?v=03d0d88caf6f';
let kiteSession;
import {VistaSession} from './vista_driver.js?v=03d0d88caf6f';
let vistaSession;
import {CedarSession} from './cedar_driver.js?v=03d0d88caf6f';
let cedarSession;
import {PivotSession} from './pivot_driver.js?v=03d0d88caf6f';
let pivotSession;
import {LeverSession} from './lever_driver.js?v=03d0d88caf6f';
let leverSession;
import {SpanSession} from './span_driver.js?v=03d0d88caf6f';
let spanSession;
import {PrismSession} from './prism_driver.js?v=03d0d88caf6f';
let prismSession;
import {VaultSession} from './vault_driver.js?v=03d0d88caf6f';
let vaultSession;
import {KeelSession} from './keel_driver.js?v=03d0d88caf6f';
let keelSession;
import {AxisSession} from './axis_driver.js?v=03d0d88caf6f';
let axisSession;
import {Flux} from './flux_policy.js?v=03d0d88caf6f';
import {Pulse} from './pulse_policy.js?v=03d0d88caf6f';
import {jumpVision as pulseVision} from './jump_vision.js?v=03d0d88caf6f';
import {Tack} from './tack_policy.js?v=03d0d88caf6f';
import {Reef} from './reef_policy.js?v=03d0d88caf6f';
import {Sail} from './sail_policy.js?v=03d0d88caf6f';
import {flankCloud} from './jump_vision.js?v=03d0d88caf6f';
// Browser-local simulation: the driver gets only proprioception and sparse optical returns.
import {generatePeople,peopleModes} from './nav_people.js?v=03d0d88caf6f';
import {balanceAction} from './jump_balance.js?v=03d0d88caf6f';
import {generateMotion,movingModes,moversAt} from './nav_carts.js?v=03d0d88caf6f';
import {loadMuJoCo,loadRobot,makeXML,Physics,LandingStats,EnergyMeter} from './drive_wasm.js?v=03d0d88caf6f';
import {Pilot} from './drive_policy.js?v=03d0d88caf6f';
import {Grip} from './grip_policy.js?v=03d0d88caf6f';
import {Sense,readSensors} from './grip_sense.js?v=03d0d88caf6f';
import {Arc} from './arc_policy.js?v=03d0d88caf6f';
import {Orbit} from './orbit_policy.js?v=03d0d88caf6f';
import {Delta,Chain,Blend,Horizon,Conditional,Effect,Settle,Phase,Margin,Axle,Reserve,Joint,Wide,Adaptive,Load,Online,applyRoad} from './grip_online.js?v=03d0d88caf6f';
import {stairObserver} from './stair_observer.js?v=03d0d88caf6f';
import {VectorPolicy} from './vector_policy.js?v=03d0d88caf6f';
import {Obstacle} from './vector_obstacle.js?v=03d0d88caf6f';
import {Fusion} from './fusion_policy.js?v=03d0d88caf6f';
import {Recovery} from './recovery_policy.js?v=03d0d88caf6f';
import {Summit} from './summit_policy.js?v=03d0d88caf6f';
import {Quad} from './quad_policy.js?v=03d0d88caf6f';
import {Traction} from './traction_policy.js?v=03d0d88caf6f';
import {Relay} from './relay_policy.js?v=03d0d88caf6f';
import {Stride} from './stride_policy.js?v=03d0d88caf6f';
import {Tempo} from './tempo_policy.js?v=03d0d88caf6f';
import {Support} from './support_policy.js?v=03d0d88caf6f';
import {Flow} from './flow_policy.js?v=03d0d88caf6f';
import {Range} from './range_policy.js?v=03d0d88caf6f';
import {Crossing} from './jump_control.js?v=03d0d88caf6f';

let assets, sim, actor, state, route, lastTime, peakPitch, carry=0, terminal='', started=false;
const deg=180/Math.PI;
// Retain the original hand-tuned gait as a test baseline only.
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
// Unlike the straight-line map, this HUD uses only the current depth
// frame. A sidestep or yaw change would invalidate historical straight tracks.
function opticalGrid(points){
  const z=points.map(p=>p[2]).sort((a,b)=>a-b);
  const floor=z[Math.floor(z.length*.1)];
  const grid=Array(2560).fill(null);
  for(const [x,y,h] of points){
    if(x<-.6||x>=2.6||Math.abs(y)>=.5||h<floor-.15)continue;
    const k=Math.floor((x+.6)/.025)*20+Math.floor((y+.5)/.05);
    grid[k]=Math.max(grid[k]??-100,Math.round((h-floor)*100));
  }
  return grid;
}

// Same 13 sectors as drive_server.navigation_ranges. Physics.depth() gives
// gravity-levelled points relative to the trunk. Undo just the horizontal
// camera offset so the range and angle originate at the D435 depth imager.
export function navigationRanges(points,rot,yaw){
  if(!points.length)return null;
  const c=Math.cos(yaw),s=Math.sin(yaw);
  const dx=.4075*rot[0]+.1*rot[2],dy=.4075*rot[3]+.1*rot[5];
  const ox=c*dx+s*dy,oy=c*dy-s*dx;
  const ranges=Array(13).fill(4);
  for(const [x,y,h] of points){
    if(h<=-.23)continue;
    const i=Math.floor(Math.atan2(y-oy,x-ox)*deg/5+6.5);
    if(i>=0&&i<13)ranges[i]=Math.min(ranges[i],Math.hypot(x-ox,y-oy));
  }
  return ranges.map(r=>Math.max(.18,Math.round(1000*r)/1000));
}

export class Navigator {
  constructor({courses,navChallenges,vector,fusion,recovery,summit,quad,traction,relay,stride,tempo,support,range,flow,...weights},assist=false,{recover=true,balance=true,feedback=true}={}){
    this.terrain=new Pilot(weights);
    this.sense=weights.senseEnabled?new Sense(weights.gripSense):null;
    this.orbit=weights.tackEnabled?new Tack(weights,flankCloud):weights.reefEnabled?new Reef(weights,flankCloud):weights.sailEnabled?new Sail(weights,flankCloud):weights.arcEnabled?new Arc(weights.orbit,weights.arc):weights.orbitEnabled?new Orbit(weights.orbit):null;
    this.cameraMotor=this.sense&&weights.jumpMotor;
    if(this.sense)weights.deltaEnabled=true;
    const chain=weights.deltaEnabled||weights.chainEnabled;
    const recoveryActor=weights.deltaEnabled?Delta:chain?Chain:weights.blendEnabled?Blend:weights.horizonEnabled?Horizon:weights.conditionalEnabled?Conditional:Effect;
    this.grip=assist==='nav'||!weights.grip?null:!weights.gripOnline?new Grip(weights.grip):
      weights.gripPhase&&weights.gripMargin&&weights.gripAxle&&weights.gripReserve&&weights.gripJoint?new (weights.gripSettle?(weights.gripEffect?recoveryActor:Settle):Phase)({...weights.gripOnline,
        ...weights.gripLoad,...weights.gripAdaptive,...weights.gripWide,...weights.gripJoint,...weights.gripReserve,...weights.gripAxle,...weights.gripMargin,...weights.gripPhase,...weights.gripSettle,...weights.gripEffect,
        ...(weights.conditionalEnabled||weights.horizonEnabled||weights.blendEnabled||chain?weights.gripConditional:{}),
        ...(weights.horizonEnabled||weights.blendEnabled||chain?weights.gripHorizon:{}),
        ...(weights.blendEnabled||chain?weights.gripBlend:{}),...(chain?weights.gripChain:{}),
        ...(weights.deltaEnabled?weights.gripDelta:{})}):
      weights.gripMargin&&weights.gripAxle&&weights.gripReserve&&weights.gripJoint?new Margin({...weights.gripOnline,
        ...weights.gripLoad,...weights.gripAdaptive,...weights.gripWide,...weights.gripJoint,...weights.gripReserve,...weights.gripAxle,...weights.gripMargin}):
      weights.gripAxle&&weights.gripReserve&&weights.gripJoint?new Axle({...weights.gripOnline,...weights.gripLoad,
        ...weights.gripAdaptive,...weights.gripWide,...weights.gripJoint,...weights.gripReserve,...weights.gripAxle}):
      weights.gripReserve&&weights.gripJoint?new Reserve({...weights.gripOnline,...weights.gripLoad,...weights.gripAdaptive,...weights.gripWide,...weights.gripJoint,...weights.gripReserve}):
      weights.gripJoint?new Joint({...weights.gripOnline,...weights.gripLoad,...weights.gripAdaptive,...weights.gripWide,...weights.gripJoint}):
      weights.gripWide?new Wide({...weights.gripOnline,...weights.gripLoad,...weights.gripAdaptive,...weights.gripWide}):
      weights.gripAdaptive?new Adaptive({...weights.gripOnline,...weights.gripLoad,...weights.gripAdaptive}):
      weights.gripLoad?new Load({...weights.gripOnline,...weights.gripLoad}):new Online(weights.gripOnline);
    this.vector=new VectorPolicy(vector);
    // Keep 'quad' for the archived, depth-only off-road audit.
    this.traction=['traction','relay','stride','tempo','support','range','flow'].includes(assist);
    this.quad=assist==='flow'?new Flow(quad,traction,relay,stride,tempo,support,range,flow,feedback):
              assist==='range'?new Range(quad,traction,relay,stride,tempo,support,range,feedback):
              assist==='support'?new Support(quad,traction,relay,stride,tempo,support,feedback):
              assist==='tempo'?new Tempo(quad,traction,relay,stride,tempo,feedback):
              assist==='stride'?new Stride(quad,traction,relay,stride,feedback):
              assist==='relay'?new Relay(quad,traction,relay,feedback):
              this.traction?new Traction(quad,traction,feedback):assist==='quad'?new Quad(quad):null;
    this.flat=assist==='flat';
    this.navigation=assist==='nav';
    this.fusion=assist==='fusion';
    // The explicit opt-out replays the published, original fusion policy.
    this.recovery=this.fusion&&recover?new Recovery(recovery):null;
    this.summit=this.recovery&&balance?new Summit(summit):null;
    this.obstacle=this.fusion?new Fusion(fusion):assist===true?new Obstacle():null;
    this.resetTargets();
  }
  resetTargets(){
    this.vx=this.vy=this.yawRate=0;
    this.detected=this.avoiding=false;
    this.stage='idle';
  }
  captureRearDepth(sim){
    const stamp=(sim.tick-10)*.02;
    if(stamp===this.rearDepthTime)return;
    this.rearDepth=sim.rearDepth();
    this.rearDepthTime=stamp;
    const pos=this.sense?.position??sim.d.qpos;
    this.rearDepthPose=[pos[0],pos[1],sim.yaw*deg];
  }
  captureNavDepth(sim,depth){
    this.navDepth=navigationRanges(depth,sim.rot,sim.yaw);
    this.navDepthTime=(sim.tick-10)*.02;
    // Copy the pose at exposure. MuJoCo mutates qpos on the next tick.
    const pos=this.sense?.position??sim.d.qpos;
    this.navDepthPose=[pos[0],pos[1],sim.yaw*deg];
  }
  // Mirror Session._jump. Run inside the fixed-step loop, independent of frame rate.
  jumpStep(sim,request,speed,vy,yaw){
    const phase=this.jumpPhase;
    if(phase==='done'||phase==='aborted')return request?[0,0,0]:[speed,vy,yaw];
    if(!request||speed<=0||vy||yaw){
      if(phase){this.jumpPhase='aborted';this.jumpFrame=null}
      return [speed,vy,yaw];
    }
    const b=this.rail,dx=b.x-sim.d.qpos[0];
    if(this.jumpFrame==null){
      const clear=b.kind==='hurdle'&&b.hx<=.020&&b.hz<=.025&&
        (phase||dx>=2.3&&Math.abs(sim.speed)<.06)&&
        Math.abs(sim.d.qpos[1]-b.y)<.035&&sim.rot[0]>.997&&sim.rot[8]>.997&&
        this.navDepth&&Math.min(...this.navDepth)>1.9&&(sim.tick-10)*.02-this.navDepthTime<=.16&&
        (dx>.74||dx>=.70&&sim.speed>=1.16&&sim.speed<=1.26);
      if(!clear){this.jumpPhase='aborted';return [0,0,0]}
      if(dx>.74){this.jumpPhase='runup';return [1.2,0,0]}
      this.jumpFrame=0;
    }else this.jumpFrame++;
    const f=this.jumpFrame;
    if(f>=50){
      this.jumpFrame=null;this.jumpPhase='done';return [speed,vy,yaw];
    }
    this.jumpPhase=f<14?'crouch':f<19?'push':f<29?'tuck':'land';
    return [1.2,0,0];
  }
  step(sim,{speed=0,vy=0,yaw_rate=0,jump=false,skill=null}={}){
    if(this.sense){
      sim.sense=this.sense;
      if(this.orbit)this.orbit.prior=this.sense.force.reduce((s,v)=>s+v,0);
      this.sense.update(readSensors(sim));
    }
    if(this.flat){
      speed=Math.min(speed,vy||yaw_rate ? .8 : 5);
      if(speed>2.2)sim.enableSprint();
      // Brake first if a turn or lateral gait is requested during a sprint.
      if(sim.wheelScale===80&&(vy||yaw_rate)&&Math.max(Math.abs(sim.speed),Math.abs(this.vector.vx))>1.05){
        speed=vy=yaw_rate=0;
      }
    }
    const obs=sim.observe(Math.max(0,speed));
    if(this.navigation&&sim.tick>=10&&obs.depth)this.captureNavDepth(sim,obs.depth);
    if(this.navigation&&sim.tick>=10&&sim.tick%5===0)this.captureRearDepth(sim);
    // Any straight departure can produce an isolated optical crossing
    // proposal. A staircase/floor without a visible landing stays on Pilot.
    if(this.orbit&&this.optical&&this.crossing?.phase==='done'&&!this.orbit.bypass)this.crossing=null;
    const scanNow=this.orbit?sim.tick>=10&&sim.tick%5===0&&speed<=.8:sim.tick===10;
    if(this.cameraMotor&&!this.crossing&&scanNow&&speed>0&&!vy&&!yaw_rate){
      const candidate=new Crossing(this.cameraMotor);
      candidate.deskew=this.orbit?.previous>=0||!!this.orbit?.arc&&Math.abs(sim.rot[3])>.001;
      candidate.capture(sim);
      const v=candidate.view;
      if(v&&!v.clipped&&(this.orbit?
        v.height<=.20&&v.distance>=2.12&&v.distance<=2.8&&Math.abs(v.lateral)<=.25&&v.width>=.55&&v.depth<=.40:
        v.landing==='clear'&&Math.abs(v.lateral)<.08)){
        this.crossing=candidate;
        this.optical=true;
      }
    }
    if(this.rail)[speed,vy,yaw_rate]=this.jumpStep(sim,jump,speed,vy,yaw_rate);
    if(this.crossing){
      const c=this.crossing;
      if(this.orbit){
        if(!c.globalRoute||!['','done','aborted'].includes(c.phase))
          skill=this.orbit.request(c,speed,vy,yaw_rate,sim,this.sense);
      }else if(this.sense&&!c.globalRoute)skill=this.sense.request(c,speed,vy,yaw_rate,sim.speed);
      if(skill==='scan'&&c.phase!=='scan'&&this.rails?.length>1){
        const pos=this.sense?.position??sim.d.qpos;
        const x=pos[0]+2.5*sim.rot[0],y=pos[1]+2.5*sim.rot[3];
        const dist=r=>Math.hypot(r.box.x-x,r.box.y-y);
        this.railGeom=this.rails.reduce((a,b)=>dist(b)<dist(a)?b:a).id;
      }
      const align=c.globalRoute&&skill==='align';
      if(skill==='recenter'){
        if(c.phase||c.skill)throw Error('Invalid approach');
        c.corrected=true;
        this.vector.heading=0;
        speed=.14;
        vy=Math.max(-.18,Math.min(.18,-2.1*this.sense.position[1]-.32*sim.ay));
        yaw_rate=0;
      }else [speed,vy,yaw_rate]=c.update(sim,align?null:skill,speed,vy,yaw_rate);
      if(this.orbit?.sail&&this.orbit.bypass)this.vector.heading=0;
      if(this.orbit?.bypass)[speed,vy,yaw_rate]=this.orbit.follow(speed,vy,yaw_rate,this.sense.position,sim);
      if(align||((c.globalRoute||c.corrected)&&['scan','runup','roll','step'].includes(c.phase)))
        this.vector.heading=sim.yaw-6*(sim.yaw-Math.PI*Math.round(sim.yaw/Math.PI))-.16*sim.d.qvel[5];
      sim.wheelSurface=['step','roll'].includes(c.phase)?this.railGeom:null;
    }
    let terrain=false;
    this.stage='idle';
    if(this.obstacle&&(!this.crossing||this.crossing.phase==='done')){
      // Only the sparse camera and IMU cross the policy boundary.
      const advice=this.obstacle.step({depth:obs.depth,yaw:sim.yaw,ax:sim.ax,ay:sim.ay},speed);
      this.detected=!!advice.detected;
      this.avoiding=speed>0&&!vy&&!yaw_rate;
      if(this.avoiding){
        ({vx:speed,vy,yaw_rate}=advice);
        if(this.fusion){
          this.stage=advice.stage;
          terrain=advice.terrain;
          // The lower layer consumes the policy's speed, not the held key.
          obs.body[0]=speed;
          obs.body[2]=speed-obs.body[1];
        }
      }
    }
    if(this.sense){
      const c=this.crossing,s=this.sense;
      const crossing=c?.skill&&c.phase!=='done'&&c.phase!=='aborted';
      const floor=this.terrain.surface;
      const rough=this.fusion?terrain:floor.faces.some(e=>e.x-floor.x<1.6);
      const avoid=this.detected||this.stage==='align'||vy||yaw_rate||skill==='detour';
      const choice=crossing?({roll:'roll',step:'stairs',jump:'jump',manual:'jump'})[c.skill]:
        s.choose({move:speed||vy||yaw_rate,stairs:rough,avoid});
      if(this.fusion&&this.avoiding)terrain=choice==='stairs';
      if(choice==='stop')speed=vy=yaw_rate=0;
      s.action=choice;
      s.counts[choice]++;
    }
    this.vx=speed;
    this.vy=vy;
    this.yawRate=yaw_rate;
    // Continue braking or bringing the feet down, then hand sustained
    // straight driving back to the depth-guided terrain controller.
    const settling=this.vector.active&&(!speed||this.vector.level||this.vector.turn||this.vector.vx>.8);
    const guided=this.fusion ? this.avoiding&&!terrain : this.obstacle&&sim.tick>=10;
    const useVector=vy||yaw_rate||speed>.8||settling||guided||(this.navigation&&sim.tick>=10)||
      (this.sense&&this.crossing&&this.crossing.phase!=='done');
    if(useVector){
      this.quad?.reset();
      const action=this.vector.step(speed,vy,yaw_rate,sim.speed,sim.lateralSpeed,sim.yaw,sim.d.qvel[5]);
      if(obs.depth)this.grid=opticalGrid(obs.depth);
      this.front=this.rear=!!this.vector.swing;
      this.resetMap=true;
      if(this.jumpFrame==null&&!this.crossing)return sim.step(action);
      const c=this.crossing;
      let applied=c?c.override(action):{...action,jumpFrame:this.jumpFrame};
      if(c?.skill==='jump'&&c.frame!=null){
        if(c.frame===0)sim.landing?.arm();
        applied=balanceAction(c.frame,sim.pitch,sim.roll,sim.d.qvel.subarray(3,6),applied,c.gains);
        applied=c.absorb(sim.pitch,sim.d.qvel[4],applied);
      }
      const state=sim.step(applied);
      this.front=sim.applied[2]<-.125;
      this.rear=sim.applied[10]<-.125;
      return state;
    }
    if(this.resetMap){
      this.vector.reset();
      this.terrain=new Pilot(this.terrain.p);
      this.resetMap=false;
    }
    if(this.fusion&&terrain){
      const w=this.obstacle.w;
      this.terrain.fusionLead=[w.front_lead,w.rear_lead];
    }
    this.terrain.recovery=terrain?this.recovery:null;
    this.terrain.summit=terrain?this.summit:null;
    let action=this.terrain.act(obs,speed,0);
    if(this.grip?.sense){
      if(speed>0)action.delta=this.grip.step(obs,this.terrain.surface,action.delta,sim.axleV,(this.sense||sim.wheelFeedback()).force);
      else this.grip.reset();
    }else if(this.grip)action.delta=this.grip.step(obs,this.terrain.surface,action.delta);
    if(this.grip?.direct)action.driveBias=this.grip.direct;
    if(this.quad){
      if(speed>0){
        if(this.traction){
          const {force,height}=this.sense||sim.wheelFeedback();
          this.quad.force=force;
          this.quad.hubs=height;
        }
        action=this.quad.step(obs.depth,sim.rot,sim.d.qvel.subarray(3,6),sim.speed,speed,action,[sim.ax,sim.ay]);
      } else this.quad.reset();
    }
    if(this.fusion&&terrain){
      const rate=sim.d.qvel[5],trim=this.obstacle.trim(sim.yaw,rate);
      action.steer+=this.recovery?this.recovery.trim(trim,sim.yaw,rate,this.terrain.surface):trim;
    }
    this.grid=this.terrain.grid;
    this.front=this.terrain.last[1]<-.05;
    this.rear=this.terrain.last[4]<-.05;
    return sim.step(action);
  }
}

async function loadController(){
  for(let attempt=0;attempt<2;attempt++){
    const ctrl=new AbortController(),timer=setTimeout(()=>ctrl.abort(),25000);
    try{
      const r=await fetch('./controller.json?v=03d0d88caf6f',{signal:ctrl.signal,cache:attempt?'reload':'default'});
      if(!r.ok)throw Error('HTTP '+r.status);
      return await r.json();
    }catch(err){
      if(attempt)throw Error('策略权重加载失败 · '+err.message);
    }finally{clearTimeout(timer)}
  }
}
export async function config(progress){
  assets=await Promise.all([loadMuJoCo('./mujoco',progress),loadRobot(),loadController()]);
  const {courses,stairTrials={}}=assets[2];
  return {dt:.02,stairRamps,stairTrials,courses:courses.map(({id,name})=>({id,name}))};
}

// Reproduce the driver's speed requests at control ticks, independently of
// rendering. Navigator sees only the resulting command, never the route or clock.
// Preserve the exact initial and terminal requests from 09c27a4, before
// display rounding. Switching the road must leave the speed history unchanged.
const stairRamps={
  brake:[.5826450216252125,.46834386508504394],
  nearby:[.576530661014258,.4667548405198613],
  rise:[.4602350455132546,.5947472889506026]
};
export function stairCommand(ramp,tick,speed,trial=null){
  if(ramp==='steady'||speed<=0)return speed;
  if(trial)return trial.speed+(trial.end-trial.speed)*Math.min(1,Math.max(0,(tick*.02-trial.start)/trial.duration));
  const [start,end]=stairRamps[ramp];
  return start+(end-start)*Math.min(1,Math.max(0,(tick*.02-3.)/1.3));
}
const splitTicks=[150,300,450,600,800,1050,1350];
const crossTicks=[2.76,6.26,8.84,12.16,15.8,20.3,26.1].map(t=>Math.ceil(t/.02));
const shiftTicks=[131,295,452,596,810,1035,1327];
const schedules={
  quad_48131:{start:.68,alternate:.52,ticks:splitTicks},
  quad_48131_slow:{start:.52,alternate:.68,ticks:splitTicks},
  quad_50123:{start:.67,alternate:.54,ticks:crossTicks},
  quad_52124:{start:.66,alternate:.53,ticks:[122,289,459,586,823,1026,1343]},
  quad_54122_split:{start:.65,alternate:.54,ticks:shiftTicks},
  quad_54123_split:{start:.65,alternate:.54,ticks:shiftTicks},
  quad_54123_cross:{start:.54,alternate:.65,ticks:shiftTicks},
  quad_56123_split:{start:.64,alternate:.55,ticks:[128,287,456,585,802,1038,1342]}
};
export function scheduledSpeed(course,tick,speed,vy=0,yawRate=0){
  const plan=schedules[course];
  if(!plan||speed!==plan.start||vy||yawRate)return speed;
  let count=0;
  while(count<plan.ticks.length&&tick>=plan.ticks[count])count++;
  return count%2 ? plan.alternate : speed;
}

function movingObjects(motion,t){
  if(!motion)return [];
  return motion.people?motion.people.map(p=>p.snapshot()):moversAt(motion,t);
}

// An arrived point navigator stops issuing commands. Keep its idle clock
// current so a new selection cannot integrate time spent reading the result.
export function holdLinkClock(){
  if(route?.challenge?.startsWith('link')){
    carry=0;
    lastTime=performance.now();
  }
}

export async function drive({course,speed=0,turn=0,side=0,vy=.18*side,yaw_rate=.45*turn,stop,reset,paused,challenge='off',motionSeed=42,peopleReact=true,jump=false,skill=null,navPeriodMs,stairGrip='normal',stairPolicy='auto',stairRamp='steady'}){
  if(![null,'align','scan','roll','step','jump','detour','manual'].includes(skill))throw Error('无效的试验道动作');
  if(typeof jump!=='boolean')throw Error('无效的跳跃请求');
  const [M,robot,{stairTrials={},...params}]=assets;
  const now=performance.now();
  if(course==='nav_hub'&&['forge','forge_stop','forge_pair_stop'].includes(challenge)){
    if(!forgeSession||reset||forgeSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      if(vistaSession){vistaSession.dispose();vistaSession=null}
      if(kiteSession){kiteSession.dispose();kiteSession=null}
      if(apexSession){apexSession.dispose();apexSession=null}
      if(novaSession){novaSession.dispose();novaSession=null}
      if(echoSession){echoSession.dispose();echoSession=null}
      forgeSession?.dispose();
      const terrain=challenge==='forge'?params.forgeTerrain:
        challenge==='forge_stop'?params.forgeStopTerrain:params.forgePairStopTerrain;
      forgeSession=new ForgeSession(M,robot,terrain,params.forge,now);
    }
    return forgeSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(forgeSession){forgeSession.dispose();forgeSession=null}
  if(stairPolicy==='forge')throw Error('Forge 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['echo','echo_stop','echo_pair_stop'].includes(challenge)){
    if(!echoSession||reset||echoSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      if(vistaSession){vistaSession.dispose();vistaSession=null}
      if(kiteSession){kiteSession.dispose();kiteSession=null}
      if(apexSession){apexSession.dispose();apexSession=null}
      if(novaSession){novaSession.dispose();novaSession=null}
      echoSession?.dispose();
      const terrain=challenge==='echo'?params.echoTerrain:
        challenge==='echo_stop'?params.echoStopTerrain:params.echoPairStopTerrain;
      echoSession=new EchoSession(M,robot,terrain,params.echo,now);
    }
    return echoSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(echoSession){echoSession.dispose();echoSession=null}
  if(stairPolicy==='echo')throw Error('Echo 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['nova','nova_stop','nova_pair_stop'].includes(challenge)){
    if(!novaSession||reset||novaSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      if(vistaSession){vistaSession.dispose();vistaSession=null}
      if(kiteSession){kiteSession.dispose();kiteSession=null}
      if(apexSession){apexSession.dispose();apexSession=null}
      novaSession?.dispose();
      const terrain=challenge==='nova'?params.novaTerrain:
        challenge==='nova_stop'?params.novaStopTerrain:params.novaPairStopTerrain;
      novaSession=new NovaSession(M,robot,terrain,params.nova,now);
    }
    return novaSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(novaSession){novaSession.dispose();novaSession=null}
  if(stairPolicy==='nova')throw Error('Nova 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['apex','apex_stop','apex_pair_stop'].includes(challenge)){
    if(!apexSession||reset||apexSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      if(vistaSession){vistaSession.dispose();vistaSession=null}
      if(kiteSession){kiteSession.dispose();kiteSession=null}
      apexSession?.dispose();
      const terrain=challenge==='apex'?params.apexTerrain:
        challenge==='apex_stop'?params.apexStopTerrain:params.apexPairStopTerrain;
      apexSession=new ApexSession(M,robot,terrain,params.apex,now);
    }
    return apexSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(apexSession){apexSession.dispose();apexSession=null}
  if(stairPolicy==='apex')throw Error('Apex 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['kite','kite_stop','kite_pair_stop'].includes(challenge)){
    if(!kiteSession||reset||kiteSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      if(vistaSession){vistaSession.dispose();vistaSession=null}
      kiteSession?.dispose();
      const terrain=challenge==='kite'?params.kiteTerrain:
        challenge==='kite_stop'?params.kiteStopTerrain:params.kitePairStopTerrain;
      kiteSession=new KiteSession(M,robot,terrain,params.kite,now);
    }
    return kiteSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(kiteSession){kiteSession.dispose();kiteSession=null}
  if(stairPolicy==='kite')throw Error('Kite 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['vista','vista_stop','vista_pair_stop'].includes(challenge)){
    if(!vistaSession||reset||vistaSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      vistaSession?.dispose();
      const terrain=challenge==='vista'?params.vistaTerrain:
        challenge==='vista_stop'?params.vistaStopTerrain:params.vistaPairStopTerrain;
      vistaSession=new VistaSession(M,robot,terrain,params.vista,now);
    }
    return vistaSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(vistaSession){vistaSession.dispose();vistaSession=null}
  if(stairPolicy==='vista')throw Error('Vista 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['cedar','cedar_stop','cedar_pair_stop'].includes(challenge)){
    if(!cedarSession||reset||cedarSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      cedarSession?.dispose();
      const terrain=challenge==='cedar'?params.cedarTerrain:
        challenge==='cedar_stop'?params.cedarStopTerrain:params.cedarPairStopTerrain;
      cedarSession=new CedarSession(M,robot,terrain,params.cedar,now);
    }
    return cedarSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(cedarSession){cedarSession.dispose();cedarSession=null}
  if(stairPolicy==='cedar')throw Error('Cedar 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['pivot','pivot_stop','pivot_pair_stop'].includes(challenge)){
    if(!pivotSession||reset||pivotSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      pivotSession?.dispose();
      const terrain=challenge==='pivot'?params.pivotTerrain:
        challenge==='pivot_stop'?params.pivotStopTerrain:params.pivotPairStopTerrain;
      pivotSession=new PivotSession(M,robot,terrain,params.pivot,now);
    }
    return pivotSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(pivotSession){pivotSession.dispose();pivotSession=null}
  if(stairPolicy==='pivot')throw Error('Pivot 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['lever','lever_stop','lever_pair_stop'].includes(challenge)){
    if(!leverSession||reset||leverSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      leverSession?.dispose();
      const terrain=challenge==='lever'?params.leverTerrain:
        challenge==='lever_stop'?params.leverStopTerrain:params.leverPairStopTerrain;
      leverSession=new LeverSession(M,robot,terrain,params.lever,now);
    }
    return leverSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(leverSession){leverSession.dispose();leverSession=null}
  if(stairPolicy==='lever')throw Error('Lever 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&['span','span_stop','span_pair_stop'].includes(challenge)){
    if(!spanSession||reset||spanSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      spanSession?.dispose();
      const terrain=challenge==='span'?params.spanTerrain:
        challenge==='span_stop'?params.spanStopTerrain:params.spanPairStopTerrain;
      spanSession=new SpanSession(M,robot,terrain,params.span,now);
    }
    return spanSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(spanSession){spanSession.dispose();spanSession=null}
  if(stairPolicy==='span')throw Error('Span 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&(challenge==='prism'||challenge==='prism_stop')){
    if(!prismSession||reset||prismSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      prismSession?.dispose();
      const terrain=challenge==='prism'?params.prismTerrain:params.prismStopTerrain;
      prismSession=new PrismSession(M,robot,terrain,params.prism,now);
    }
    return prismSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(prismSession){prismSession.dispose();prismSession=null}
  if(stairPolicy==='prism')throw Error('Prism 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&(challenge==='vault'||challenge==='vault_stop')){
    if(!vaultSession||reset||vaultSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      vaultSession?.dispose();
      const terrain=challenge==='vault'?params.vaultTerrain:params.vaultStopTerrain;
      vaultSession=new VaultSession(M,robot,terrain,params.vault,now);
    }
    return vaultSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(vaultSession){vaultSession.dispose();vaultSession=null}
  if(stairPolicy==='vault')throw Error('Vault 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&(challenge==='keel'||challenge==='keel_stop')){
    if(!keelSession||reset||keelSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      keelSession?.dispose();
      const terrain=challenge==='keel'?params.keelTerrain:params.keelStopTerrain;
      keelSession=new KeelSession(M,robot,terrain,params.keel,now);
    }
    return keelSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(keelSession){keelSession.dispose();keelSession=null}
  if(stairPolicy==='keel')throw Error('Keel 仅支持移动横障和主动制动试验道');

  if(course==='nav_hub'&&challenge==='axis'){
    if(!axisSession||reset){
      if(sim){sim.dispose();sim=null}
      axisSession?.dispose();
      axisSession=new AxisSession(M,robot,params.axisTerrain,params.axis,now);
    }
    return axisSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(axisSession){axisSession.dispose();axisSession=null}
  if(stairPolicy==='axis')throw Error('Axis 仅支持连续移动横障试验道');

  const fusion=course.startsWith('fusion'),quad=course.startsWith('quad_');
  const navigation=course==='nav'||course==='nav_hub';
  const variants=params.navChallenges?.[course];
  const people=course==='nav_hub'&&peopleModes.includes(challenge);
  const dynamic=people||(course==='nav_hub'&&movingModes.includes(challenge));
  if(typeof peopleReact!=='boolean')throw Error('无效的行人互动开关');
  if(!Number.isInteger(motionSeed)||motionSeed<0||motionSeed>999999)throw Error('随机种子应为 0 至 999999 的整数');
  if(!dynamic&&challenge!=='off'&&(!navigation||typeof challenge!=='string'||!variants||!Object.hasOwn(variants,challenge)))
    throw Error('未知的临时障碍场景');
  if(stairGrip!=='normal'&&(course!=='stairs_80'||!['slow','slowPrevious','low','slick','previous','classic','smooth',
    'smoothPrevious','patch','patchPrevious'].includes(stairGrip)))
    throw Error('仅四级 8 cm 台阶可切换附着条件');
  if(!['auto','sense','orbit','arc','sail','reef','tack','pulse','flux'].includes(stairPolicy)&&(course!=='stairs_80'||!['delta','chain','blend','horizon','conditional','effect','settle','phase','margin','axle','reserve','joint','wide','adaptive','load','online','initial','classic'].includes(stairPolicy)))
    throw Error('无效的台阶策略');
  const trial=Object.hasOwn(stairTrials,stairRamp)?stairTrials[stairRamp]:null;
  if(stairRamp!=='steady'&&(course!=='stairs_80'||typeof stairRamp!=='string'||(!trial&&!Object.hasOwn(stairRamps,stairRamp))))
    throw Error('无效的台阶变速指令');
  const fresh=!sim || course!==route.id || reset || stairGrip!==route.stairGrip ||
    stairPolicy!==route.stairPolicy || stairRamp!==route.stairRamp;
  if(fresh){
    const base=params.courses.find(x=>x.id===course);
    if(!base)throw Error('找不到地形');
    // Keep the cached course immutable. A reset with no challenge removes the boxes.
    const motion=people?generatePeople(challenge,motionSeed,peopleReact):
      dynamic?generateMotion(challenge,motionSeed):null;
    const spec={...base,challenge,motionSeed,motion,stairGrip,stairPolicy,stairRamp,movers:movingObjects(motion,0),
      boxes:people?base.boxes.concat(motion.boxes):dynamic||challenge==='off'?base.boxes:base.boxes.concat(variants[challenge])};
    if(['flux','pulse','tack','reef','sail','arc','orbit'].includes(challenge))Object.assign(spec,{profile:[[-4,0],[30,0]],width:8,boxes:variants[challenge],
      floorTiles:undefined,surfaces:[],pieces:undefined,segments:[],goal:25.3});
    if(challenge==='pulse')Object.assign(spec,params.pulseTerrain);
    if(challenge==='flux')Object.assign(spec,params.fluxTerrain);
    if(sim)sim.dispose();
    sim=null;
    route=spec;
    // Navigation and the quad policy both use full-width 40 x 120 depth.
    sim=new Physics(M,makeXML(robot,spec),course==='flat'||fusion||challenge==='pulse'||challenge==='flux'?34:20,quad||navigation?'quad':course==='slalom'||fusion);
    // Road conditions and the selected gait are independent. A fixed test
    // speed is a UI preset, never an observation used to identify a case.
    const mode=challenge==='flux'?'flux':stairPolicy!=='auto'?stairPolicy:stairGrip==='classic'?'classic':
      ['previous','smoothPrevious','patchPrevious'].includes(stairGrip)?'initial':
      stairRamp!=='steady'||stairGrip==='slow'?'margin':'online';
    const weights=mode==='delta'?{...params,deltaEnabled:true}:mode==='chain'?{...params,chainEnabled:true}:mode==='blend'?{...params,blendEnabled:true}:mode==='horizon'?{...params,horizonEnabled:true}:mode==='conditional'?{...params,conditionalEnabled:true}:mode==='effect'?params:mode==='settle'?{...params,gripEffect:undefined}:mode==='phase'?{...params,gripSettle:undefined}:mode==='margin'?{...params,gripPhase:undefined}:mode==='axle'?{...params,gripMargin:undefined}:mode==='reserve'?{...params,gripAxle:undefined}:mode==='joint'?{...params,gripReserve:undefined}:mode==='wide'?{...params,gripJoint:undefined}:
      mode==='adaptive'?{...params,gripJoint:undefined,gripWide:undefined}:
      {...params,gripJoint:undefined,gripWide:undefined,gripAdaptive:undefined,
      gripLoad:mode==='load'?params.gripLoad:undefined};
    actor=new Navigator(['flux','pulse','tack','reef','sail','arc','orbit','sense'].includes(mode)?{...params,tackEnabled:mode==='tack',reefEnabled:mode==='reef',sailEnabled:mode==='sail',arcEnabled:mode==='arc',senseEnabled:true,orbitEnabled:mode==='orbit'}:weights,
      navigation?'nav':quad?'flow':fusion?'fusion':course==='flat'?'flat':course==='slalom');
    if(challenge==='pulse')actor.pulse=new Pulse(params.pulse);
    if(mode==='classic')actor.grip=null;
    if(mode==='initial')actor.grip=new Grip(params.grip);
    for(let i=0;i<10;i++)state=actor.step(sim);
    if(course==='stairs_80'){
      sim.stairs=stairObserver(sim,spec.profile,actor.grip instanceof Horizon);
      const rises=spec.profile.filter(([x,z],i,a)=>i&&a[i-1][0]===x&&a[i-1][1]<z);
      route.measure={enter:rises[0][0]-.5,exit:rises.at(-1)[0]+.6,n:0,error:0,change:0};
    }
    if(trial){
      // The course sets the road and the driver ramps the requested speed.
      // The controller only receives the current command and its own sensors.
      if(typeof trial.mu==='string'){
        route.road=trial.mu;
        applyRoad(sim,route.road,trial.low,trial.high,trial.offset);
      }else if(typeof trial.mu==='number'){
        for(let i=0;i<sim.m.ngeom;i++)
          if(sim.m.geom_bodyid[i]===0||sim.wheels.includes(i))sim.m.geom_friction[3*i]=trial.mu;
      }
    }else if(stairGrip.startsWith('smooth')||stairGrip.startsWith('patch')){
      route.road=stairGrip.startsWith('smooth')?'smooth':'patch';
      applyRoad(sim,route.road);
    }else if(stairGrip!=='normal'&&!stairGrip.startsWith('slow')){
      // Change both sides of the contact pair after identical settling.
      for(let i=0;i<sim.m.ngeom;i++)
        if(sim.m.geom_bodyid[i]===0||sim.wheels.includes(i))sim.m.geom_friction[3*i]=stairGrip==='slick'?.377:.38;
    }
    if(actor.orbit&&spec.boxes){
      actor.rails=spec.boxes.flatMap((box,i)=>box.kind==='hurdle'
        ?[{box,id:sim.geometry.findIndex(g=>g.name==='barrier_'+i)}]:[]);
      actor.railGeom=actor.rails[0]?.id;
    }
    if(challenge==='jump'&&!actor.sense)actor.rail=spec.boxes.at(-1);
    if(challenge.startsWith('leap')||challenge.startsWith('link')||(actor.sense&&challenge==='jump')){
      const motor=challenge==='leapPrevious'?params.jumpPrevious:
        challenge==='leapPower'?params.jumpPower:challenge==='leapRecovery'?params.jumpRecovery:params.jumpMotor;
      actor.crossing=new Crossing(motor,challenge.startsWith('link'));
      if(!actor.crossing.globalRoute)actor.crossing.capture(sim);
      sim.workJ=0;sim.landing=new LandingStats();sim.energy=new EnergyMeter(sim);
      actor.rails=spec.boxes.flatMap((box,i)=>box.kind==='hurdle'
        ?[{box,id:sim.geometry.findIndex(g=>g.name==='barrier_'+i)}]:[]);
      actor.railGeom=actor.rails[0].id;
      if(challenge.startsWith('leap'))sim.landing.watchRail(sim,actor.railGeom);
    }
    if(motion)sim.motion=motion;
    if(challenge==='flux'){
      sim.motion={rails:spec.rails};
      actor.flux=new Flux(params.flux);
      actor.cycles=[];
      // Resolve real collider indices once. The positions are display-only.
      spec.railIds=spec.movers.map((_,i)=>sim.geometry.findIndex(g=>g.name==='barrier_cart_'+i));
      if(sim.barriers.size!==spec.movers.length||spec.railIds.some(i=>!sim.barriers.has(i)))
        throw Error('未找到移动横障碰撞体');
    }
    if(navigation){
      actor.captureNavDepth(sim,sim.depth());
      actor.captureRearDepth(sim);
    }
    peakPitch=Math.abs(state.pitch)*deg;
    started=false; terminal=''; carry=0; lastTime=now;
  }
  const blocked=terminal || paused || stop || fresh || now-lastTime>450;
  const fixed=!blocked&&route.challenge.startsWith('link')&&[20,40,60,80].includes(navPeriodMs);
  if(blocked){
    side=speed=turn=vy=yaw_rate=0;
    actor.resetTargets();
    actor.quad?.reset();
  }
  if(![speed,vy,yaw_rate].every(Number.isFinite))throw Error('无效的速度指令');
  const cap=actor.flux?params.flux.goal:actor.pulse?params.pulse.goal:vy||yaw_rate ? .8 : course==='flat'?5:fusion?2.2:.8;
  speed=Math.max(-.45,Math.min(cap,speed));
  vy=Math.max(-.25,Math.min(.25,vy));
  yaw_rate=Math.max(-.7,Math.min(.7,yaw_rate));
  started ||= fixed || !!(vy || speed || yaw_rate);
  // Hold the settled initial state until the first input.
  // A link command spans exactly 1–4 simulation ticks, even on a slow
  // display. Manual input and callers without this field retain wall time.
  carry=paused || !started || (actor.flux&&blocked&&!stop) ? 0 : fixed ? navPeriodMs : Math.min(80,carry+now-lastTime);
  lastTime=now;
  while(carry>=20 && !terminal){
    const target=stairRamp==='steady'?scheduledSpeed(course,sim.tick-10,speed,vy,yaw_rate):
      stairCommand(stairRamp,sim.tick-10,speed,trial);
    if(route.road)applyRoad(sim,route.road,trial?.low,trial?.high,trial?.offset);
    if(actor.flux){
      const p=actor.flux,d=sim.d;
      actor.sense.update(readSensors(sim));
      if(target>0&&!side&&!turn){
        const expose=p.tick%3===0;
        const view=expose?pulseVision(sim,true):null;
        if(expose){
          actor.railDistance=view?.distance??null;
          const depth=sim.depth();
          actor.grid=opticalGrid(depth);
          actor.captureNavDepth(sim,depth);
        }
        const cmd=p.update(view,actor.sense.position[0],sim.speed,sim.rot,d.qvel.slice(3,6),
          d.qpos.slice(7,23),d.qvel.slice(6,22),actor.sense.position[1],sim.ay);
        // Monitor all 50 Hz transitions, even between rendered frames.
        if(p.phase>=0){
          if(!actor.activeCycle){
            actor.activeCycle={start:p.tick,stages:[]};
            actor.cycles.push(actor.activeCycle);
          }
          const c=actor.activeCycle;
          if(c.stages.at(-1)!==p.stage)c.stages.push(p.stage);
          c.duration=(p.tick-c.start+1)*.02;
          c.updates=p.updates;
        }else actor.activeCycle=null;
        state=sim.step(cmd);
        actor.front=sim.applied[2]<-.125;
        actor.rear=sim.applied[10]<-.125;
        if(p.veto)terminal='veto';
      }else{
        state=sim.step();
        if(p.tick)terminal='veto';
      }
      if(state.x>(actor.fluxGate||0)+.055){actor.fluxGate=state.x;actor.fluxLast=p.tick}
      if(p.tick-(actor.fluxLast||0)>=125)terminal='stall';
      if(Math.abs(state.y)>2.3)terminal='offset';
      if(p.tick>=1200*route.rails.length+300&&state.x<route.goal)terminal='timeout';
    }else if(actor.pulse){
      const p=actor.pulse,d=sim.d;
      actor.sense.update(readSensors(sim));
      // External disturbance is part of the environment, outside policy inputs.
      const start=6*sim.base;
      d.xfrc_applied.fill(0,start,start+6);
      for(const [centre,fx,roll,pitch] of route.impulses){
        if(Math.abs(state.x-centre)<.115){
          d.xfrc_applied[start]=fx;
          d.xfrc_applied[start+3]=roll;
          d.xfrc_applied[start+4]=pitch;
        }
      }
      if(target>0&&!side&&!turn){
        const view=p.start===null&&p.tick%3===0?pulseVision(sim,true):null;
        const cmd=p.update(view,actor.sense.position[0],sim.speed,sim.rot,d.qvel.slice(3,6),
          d.qpos.slice(7,23),d.qvel.slice(6,22),actor.sense.position[1],sim.ay);
        state=sim.step(cmd);
        if(p.veto)terminal='veto';
      }else{
        state=sim.step();
        if(p.tick)p.veto=true;
      }
      sim.checkBarriers();
      if(state.x>(p.gate||0)+.055){p.gate=state.x;p.last=p.tick}
      if(p.tick-(p.last||0)>=125)terminal='stall';
      if(Math.abs(state.y)>2.3)terminal='offset';
    }else state=actor.step(sim,{speed:target,vy,yaw_rate,jump,skill});
    if(sim.stairs&&actor.grip instanceof Joint){
      const {phase,wheel}=actor.grip;
      if(Math.abs(phase)>Math.abs(route.phasePeak??0))route.phasePeak=phase;
      route.wheelPeak=Math.max(route.wheelPeak??0,wheel);
      const m=route.measure;
      if(m.inside&&!m.done){
        m.trackingError=sim.d.qvel[0]-target;
        m.peakError=Math.max(m.peakError??0,Math.abs(m.trackingError));
        m.error+=m.trackingError**2;
        m.n++;
        const request=actor.grip.queue;
        if(request?.[2]>=4.99)m.frontCap=(m.frontCap??0)+20;
        if(request?.[5]>=4.99)m.rearCap=(m.rearCap??0)+20;
        if(request?.[2]<=-4.99)m.frontNeg=(m.frontNeg??0)+20;
        if(request?.[5]<=-4.99)m.rearNeg=(m.rearNeg??0)+20;
        const fraction=actor.grip.share;
        if(m.prev!=null)m.change+=Math.abs(fraction-m.prev);
        m.prev=fraction;
      }
      m.inside ||= state.x>=m.enter;
      m.done ||= state.x>=m.exit;
    }
    // Sample every control tick, including intermediate ticks on slower displays.
    peakPitch=Math.max(peakPitch,Math.abs(state.pitch)*deg);
    carry-=20;
    if(sim.obstacleHit)terminal='collision';
    else if(Math.cos(state.roll)*Math.cos(state.pitch)<Math.cos(.9))terminal='fallen';
    else if(actor.flux&&terminal){/* Retain a veto on the final step. */}
    else if((actor.pulse||actor.flux)&&state.x>=route.goal)terminal=Math.abs(state.y)<.29?'finish':'offset';
    else if(['flux','pulse','tack','reef','sail','arc','orbit'].includes(route.challenge)&&state.x>=route.goal)terminal='finish';
    else if(navigation){
      if(state.x<=route.profile[0][0]||state.x>=route.profile.at(-1)[0]||Math.abs(state.y)>=route.width/2)terminal='collision';
    }
    else if(state.x < -2.4 || state.x > (route.goal??(course==='flat'?69.2:19.2)) || Math.abs(state.y)>route.width/2-.32)terminal='finish';
    else if(course==='slalom'&&state.x>=6.2)terminal='finish';
    else if(route.goal!=null&&state.x>=route.goal)terminal='finish';
    if(terminal)actor.resetTargets();
  }
  const {x,y,z,pitch,roll,yaw,bodies,tick}=state;
  // Show contact at the displayed pose, including while the actor is reset.
  const extra=quad?{
    pieces:route.pieces,rocks:state.rocks,
    quad:{peakPitch,lift:[2,6,10,14].map(i=>sim.applied[i]*.4),
          assist:actor.quad.assist.slice(),force:(actor.sense||sim.wheelFeedback()).force,correction:actor.quad.correction.slice(),
          height:actor.quad.height.slice(),valid:actor.quad.valid.slice()}
  }:{};
  if(actor.orbit?.arc)extra.corrections=actor.orbit.corrections;
  let displayBoxes=route.boxes||[];
  if(actor.flux){
    const p=actor.flux;
    extra.orbitActions=p.actions.slice();
    extra.flux={stage:p.stage??'cruise',phase:p.phase??-1,velocity:p.velocity??null,
      tracked:p.track.length>=3,range:actor.railDistance??null,updates:p.updates,rates:p.rates,com:p.com,
      cycles:actor.cycles.map(c=>({...c,stages:c.stages.slice()}))};
    displayBoxes=route.movers.map((b,i)=>({...b,x:sim.d.geom_xpos[3*route.railIds[i]]}));
  }
  if(actor.pulse){
    const p=actor.pulse;
    extra.orbitActions=p.actions.slice();
    extra.pulse={phase:p.phase,com:p.com,rates:p.rates,seen:p.seen.length};
  }
  if(actor.orbit?.profile)extra.reefPlan=actor.orbit.profile;
  if(actor.orbit)extra.orbitActions=actor.orbit.events.map(e=>e.action);
  if(actor.sense)Object.assign(extra,{senseCounts:{...actor.sense.counts},senseAction:actor.sense.action,
    sensePose:actor.sense.position.slice(),estimatedLoads:actor.sense.force.slice()});
  const moving=speed||vy||yaw_rate||actor.vector.active;
  if(course==='stairs_80'){
    const g=actor.grip;
    extra.stairs=sim.stairs.snapshot();
    const [fl,fr,rl,rr]=(actor.sense||sim.wheelFeedback()).force;
    extra.stairs.load=[fl+fr,rl+rr];
    extra.stairs.transfer=g?.gain??null;
    if(g instanceof Settle)extra.recoveryControl={valid:g.settleWindow,active:g.settleActive,
      landing:!g.settleActive&&g.afterRelease>=.01,ready:g.settleReady,capacity:g.settleCapacity,risk:g.phaseRisk,
      entries:g.settleEntries,exits:g.settleExits,reentries:g.settleReentries,forced:g.settleForced};
    if(g instanceof Conditional){
      const direction=g.allocation%3;
      if(g instanceof Horizon)extra.recoveryControl.horizons=g.horizons;
      if(g instanceof Blend)Object.assign(extra.recoveryControl,
        {blendWeights:g.blendWeights,tractionValues:g.tractionValues});
      if(g instanceof Chain&&g.chainAction!=null)Object.assign(extra.recoveryControl,{
        frontPrediction:g.frontPrediction,forecast:g.forecast,chainAction:g.chainAction,
        chainValue:g.chainValue,slot:g.slot,ratePair:g.direct?.slice(0,2)??[0,0],
        torquePair:g.direct?.slice(2)??[0,0]});
      if(g instanceof Delta&&g.deltaAction)Object.assign(extra.recoveryControl,{
        deltaAction:g.deltaAction,chainValue:g.deltaValue,frontPrediction:g.deltaFront,
        tractionStd:g.tractionStd,forecast:null});
      Object.assign(extra.recoveryControl,{deciding:!!g.values,values:g.values,lag:g.effectLag,
        choice:[Number(g.allocation>=3),direction],allocation:['原分配','偏前轴','偏后轴'][direction]});
    }else if(g instanceof Effect)Object.assign(extra.recoveryControl,{effect:g.effectValue,gain:g.effectGain,lag:g.effectLag});
    if(g instanceof Phase)Object.assign(extra.stairs,{phaseRisk:g.phaseRisk,contactPhase:g.contactPhase});
    if(g instanceof Reserve)Object.assign(extra.stairs,{reserveWheel:g.reserveWheel,handoff:g.handoff});
    if(g instanceof Joint){
      const m=route.measure;
      Object.assign(extra.stairs,{phase:route.phasePeak??0,wheel:route.wheelPeak??0,
        frontCapMs:m.frontCap??0,rearCapMs:m.rearCap??0,
        frontNegMs:m.frontNeg??0,rearNegMs:m.rearNeg??0,
        trackingError:m.trackingError??null,peakError:m.peakError??null,
        rmse:m.n?Math.sqrt(m.error/m.n):null,loadTV:m.change});
    }
    extra.slip=g?.sense?{risk:g.risk,confidence:g.confidence,ticks:g.active,predictedFront:g.frontShare,
      uncertainty:g.uncertainty}:null;
  }
  if(actor.rail)Object.assign(extra,{jumpPhase:actor.jumpPhase||'',airborne:sim.d.ncon===0});
  if(actor.crossing){
    const c=actor.crossing;
    if(sim.workJ!=null)extra.workJ=sim.workJ;
    if(sim.landing)extra.landing={...sim.landing.totals};
    if(sim.energy)extra.energy=sim.energy.snapshot();
    Object.assign(extra,{rail:c.view,skill:c.skill,jumpPhase:c.phase,airborne:sim.d.ncon===0,
                         trigger:c.trigger,wheelContact:sim.wheelContact});
  }
  if(navigation){
    const motionTime=sim.motionTicks*.002;
    Object.assign(extra,{challenge:route.challenge,motionSeed:route.motionSeed,motionTime,
      motionKind:route.motion?.mode??null,movers:movingObjects(route.motion,motionTime)});
  }
  if(navigation)Object.assign(extra,{navDepth:actor.navDepth,navDepthTime:actor.navDepthTime,
                                    navDepthPose:actor.navDepthPose,rearDepth:actor.rearDepth,
                                    rearDepthTime:actor.rearDepthTime,rearDepthPose:actor.rearDepthPose});
  return {...extra,course,x,y,z,bodies,t:(tick-10)*.02,target:actor.flux?(moving&&!terminal?params.flux.goal:0):actor.vx,vy:actor.vy,yaw_rate:actor.yawRate,
    turn,side,stepping:!!actor.vector.level,speed:state.speed,lateral_speed:sim.lateralSpeed,gyro_z:state.gyro[2],
    pitch:pitch*deg,roll:roll*deg,yaw:yaw*deg,
    front:quad?extra.quad.lift.slice(0,2).some(x=>x<-.05):actor.front,
    rear:quad?extra.quad.lift.slice(2).some(x=>x<-.05):actor.rear,
    status:terminal||(paused?'paused':moving?'driving':started?'stopped':'ready'),
    detected:actor.detected,avoiding:actor.avoiding,stage:actor.stage,boxes:displayBoxes,surfaces:route.surfaces,
    goal:route.goal??null,segments:route.segments||[],
    grid:actor.grid,profile:route.profile,width:route.width,dx:.025,dy:.05};
}
