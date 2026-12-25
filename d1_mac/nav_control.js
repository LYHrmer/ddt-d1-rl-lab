import {crossingObs,chooseCrossing} from './nav_cross.js';
import {LinkTrip} from './nav_links.js';
import {makePlanner} from './nav_planner.js';
import {DensityPilot} from './nav_density.js';
import {MotionPilot,PeoplePilot} from './nav_motion.js';
import {DepthPilot} from './nav_ppo.js';
// Closed-loop point navigation. Only drive commands leave this module.
// Positions and speeds are in metres, packet yaw in degrees, gyro in rad/s.
const navDistance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const navXY=({x,y})=>({x,y});
const navStop=()=>({speed:0,vy:0,yaw_rate:0});
export class PointNavigator {
  constructor(planner,method='astar',localMode='classic'){
    this.localMode=localMode;
    this.planner=planner;
    this.method=method;
    this.trace=[];
    this.cancel();
  }
  get crowd(){return this.localMode==='people'||this.localMode==='density'}
  cancel(state='idle'){
    this.trip=null;
    this.crossing=null;
    this.jumping=false;
    this.state=state;
    this.active=false;
    const Pilot={density:DensityPilot,people:PeoplePilot,motion:MotionPilot,ppo:DepthPilot}[this.localMode];
    this.local=Pilot===DensityPilot?new DensityPilot(this.planner):Pilot?new Pilot():null;
    this.goal=this.invalid=null;
    this.path=[];
    this.result=null;
    this.index=0;
  }
  reserveLanding(rail,sign){
    const p=this.planner;
    const reserve={kind:'temporary',x:rail.x+sign*.78,y:rail.y,hx:.78,hy:Math.max(.85,rail.hy)};
    this.planner=makePlanner([...p.boxes,reserve],p.bounds,p.surfaces);
    if(this.staticBoxes)this.staticBoxes=this.planner.boxes;
  }
  route(r){
    this.result=this.planner.search(navXY(r),this.goal,this.method);
    const path=this.result.path;
    if(!path)return false;
    this.path=path;
    this.index=1;
    this.lastProgress=r.t;
    this.best=Infinity;
    this.nearest=Infinity;
    this.recoveryDistance=null;
    this.recoveryUsed=false;
    return true;
  }
  select(r,goal,allowJump=false,trial=null){
    // A new waypoint does not restore visibility of an object alongside
    // the body. Keep the current camera history across a live reroute.
    const previous=this.active?this.local:null;
    this.cancel();
    if(previous&&previous.constructor===this.local?.constructor)this.local=previous;
    if(!this.planner.free(goal)){
      this.invalid=navXY(goal);
      this.state='invalid';
      return false;
    }
    if(!this.planner.free(r)){this.state='blocked';return false}
    if(this.links?.length&&!this.crowd&&!trial){
      this.trace=[navXY(r)];
      this.trip=new LinkTrip(this,r,goal);
      return this.active;
    }
    this.goal=navXY(goal);
    // A tangent approach to a goal next to a pillar needs room for the
    // wheel controller's residual drift. Bias steering only, never move
    // the selected goal, the reported path or the arrival test.
    this.aim=this.goal;
    const margin=this.planner.clearance(goal)-this.planner.radius;
    const offset=Math.min(.06,.12-margin);
    if(offset>0){
      for(let i=0;i<16;i++){
        const a=i*Math.PI/8;
        const p={x:goal.x+offset*Math.cos(a),y:goal.y+offset*Math.sin(a)};
        if(this.planner.clearance(p)>this.planner.clearance(this.aim)&&
           this.planner.visible(p,goal))this.aim=p;
      }
    }
    if(!this.route(r)){
      this.cancel('unreachable');
      this.invalid=navXY(goal);
      return false;
    }
    if(allowJump&&Math.abs(r.yaw)<1&&Math.abs(r.speed)<.06&&Math.abs(r.pitch)<4&&
       this.planner.jumpLane(r,goal)&&this.jumpViewClear(r)){
      this.jumping=true;
      this.path=[navXY(r),this.goal];
      this.result={...this.result,path:this.path,length:navDistance(r,goal),jump:true,kinds:[],penalty:0,learnedSteps:0};
    }
    if(trial&&!crossingObs(r.rail,r.speed)){this.cancel('blocked');return false}
    if(trial&&Math.abs(r.yaw)<1&&Math.abs(r.speed)<.06&&
       Math.abs(r.y)<.03&&Math.abs(goal.y)<.03&&r.rail.distance>2&&goal.x-r.x-r.rail.distance>=1.9){
      this.crossing={start:r.t,speed:trial.speed,decide:trial.decide??chooseCrossing};
    }
    this.trace=[navXY(r)];
    this.active=true;
    this.state='moving';
    this.settled=null;
    this.replans=0;
    return true;
  }
  remaining(r){
    if(this.trip)return this.trip.remaining(r);
    if(!this.path.length)return 0;
    let d=navDistance(r,this.path[this.index]);
    for(let i=this.index+1;i<this.path.length;i++)d+=navDistance(this.path[i-1],this.path[i]);
    return d;
  }
  jumpViewClear(r){
    return Number.isFinite(r.navDepthTime)&&r.t>=r.navDepthTime-1e-6&&r.t-r.navDepthTime<=.16&&
      r.navDepth?.length===13&&r.navDepth.every(z=>Number.isFinite(z)&&z>1.9&&z<=4);
  }
  // Anticipate the front wheel crossing and wait for the rear wheels to clear.
  floorAt(r){
    for(const s of this.planner.surfaces){
      const dx=Math.max(0,Math.abs(s.x-r.x)-s.hx);
      const dy=Math.max(0,Math.abs(s.y-r.y)-s.hy);
      const gap=Math.hypot(dx,dy);
      if(gap<1.05)return {kind:s.kind,gap};
    }
    return null;
  }
  step(r){
    if(!this.active)return navStop();
    if(['collision','finish','fallen'].includes(r.status)){
      this.cancel('blocked');
      return navStop();
    }
    if(navDistance(r,this.trace.at(-1))>.045)this.trace.push(navXY(r));
    if(this.trip)return this.trip.step(r);
    const cross=this.crossing;
    if(cross&&!cross.finished){
      if(r.jumpPhase==='aborted'){this.cancel('blocked');return navStop()}
      if(!cross.action){
        if(r.t-cross.start<.4-1e-6)return {...navStop(),speed:cross.speed,skill:'scan'};
        cross.obs=crossingObs(r.rail,r.speed);
        if(!cross.obs){this.cancel('blocked');return navStop()}
        cross.raw=cross.decide(cross.obs);
        cross.action=r.rail.clipped||r.rail.landing!=='clear'?'detour':cross.raw;
        if(cross.action==='detour'){
          cross.finished=true;
          if(!this.route(r)){this.cancel('blocked');return navStop()}
          return {...navStop(),skill:'detour'};
        }
        this.path=[navXY(r),this.goal];
        this.result={...this.result,path:this.path,length:navDistance(r,this.goal),kinds:[],cross:cross.action};
        this.index=1;
      }
      if(r.jumpPhase!=='done')return {...navStop(),speed:.8,skill:cross.action};
      // Leave enough room for the entire base to exit the planning envelope.
      if(!this.planner.free(r)&&r.t-cross.start<9)return {...navStop(),speed:.8};
      cross.finished=true;
      this.lastProgress=r.t;this.best=Infinity;
    }
    if(this.jumping){
      if(r.jumpPhase==='aborted'||(!r.jumpPhase&&!this.jumpViewClear(r))){
        this.cancel('blocked');return navStop();
      }
      if(r.jumpPhase!=='done')return {...navStop(),speed:.8,jump:true};
      this.jumping=false;
      this.lastProgress=r.t;
      this.best=Infinity;
    }
    const distance=navDistance(r,this.goal);
    // Brake and verify the stationary pose before reporting arrival.
    // Keep the same arrival tolerance. At the last waypoint allow the
    // low-speed approach to settle closer to the requested goal.
    const brakeDistance=this.localMode==='density' ? .070 : .095;
    if(distance<=brakeDistance || (this.state==='braking'&&distance<=.15)){
      this.state='braking';
      if(this.local)this.local.mix=0;
      if(Math.hypot(r.speed,r.lateral_speed)<.045&&Math.abs(r.gyro_z)<.09){
        this.settled??=r.t;
        if(r.t-this.settled>=.20||r.status==='ready'){
          this.active=false;
          this.state='arrived';
          this.trace.push(navXY(r));
        }
      }else this.settled=null;
      return navStop();
    }
    this.settled=null;
    if(!this.planner.visible(r,this.path[this.index])){
      if(++this.replans>5||!this.route(r)){
        this.cancel('blocked');
        return navStop();
      }
    }
    // A shortcut needs extra clearance, otherwise keep tracking the bend.
    for(let j=this.path.length-1;j>this.index;j--){
      // The large map has multiple passages connecting the same rooms.
      // Blend one bend at a time and retain the planner's chosen corridor.
      if(!this.crowd&&this.planner.surfaces.length&&(j!==this.index+1||navDistance(r,this.path[this.index])>.55))continue;
      if((this.method==='calm'||this.method==='sarsa')&&this.planner.exposure(r,this.path[j])>.06){
        let via=0;
        for(let k=this.index;k<=j;k++)via+=this.planner.exposure(k===this.index?r:this.path[k-1],this.path[k]);
        if(this.planner.exposure(r,this.path[j])>via+.12&&navDistance(r,this.path[this.index])>.16)continue;
      }
      if(this.planner.visible(r,this.path[j],.10)||
         (navDistance(r,this.path[this.index])<.14&&this.planner.visible(r,this.path[j]))){
        this.index=j;
        this.best=Infinity;
        this.nearest=Infinity;
        this.recoveryDistance=null;
        this.recoveryUsed=false;
        break;
      }
    }
    const final=this.index===this.path.length-1;
    const target=final&&this.planner.visible(r,this.aim)?this.aim:this.path[this.index];
    const d=navDistance(r,this.path[this.index]);
    const yaw=r.yaw*Math.PI/180;
    let heading=Math.atan2(target.y-r.y,target.x-r.x);
    if(this.crowd&&d>(final?1.25:.65)){
      // The station walls are axis-aligned. Avoid gradually cutting across
      // a narrow passage to reach an offset waypoint beyond the passage.
      const parallel=Math.round(heading/(Math.PI/2))*(Math.PI/2);
      const shift=heading-parallel;
      if(Math.abs(shift)>.015&&Math.abs(shift)<.55){
        const s=Math.min(d,2.4);
        const along={x:r.x+s*Math.cos(parallel),y:r.y+s*Math.sin(parallel)};
        if(this.planner.visible(r,along,.08)&&!this.planner.visible(r,along,.25))heading=parallel;
      }
    }
    const delta=heading-yaw;
    const error=Math.atan2(Math.sin(delta),Math.cos(delta));
    const theta=Math.abs(error);
    // Include heading progress so turning on the spot is not mistaken for a stall.
    const score=d+.55*theta;
    // Allow a bounded evasive retreat without treating it as a navigation
    // failure. The same five-second stall detector resumes after braking.
    if(this.localMode==='people'&&r.t<this.local.retreatUntil&&r.t-this.local.retreatStart<2.2){
      this.best=Infinity;
    }
    if(score<this.best-.025){this.lastProgress=r.t;this.best=score}
    // A sidestep can get closer even while yawing away from a pedestrian.
    if(this.crowd&&d<this.nearest-.05){
      this.nearest=d;this.lastProgress=r.t;this.nearestPose=navXY(r);
    }
    // Count either a recovery after a retreat or a substantial lateral
    // detour once per waypoint. Waiting or pure reversal cannot extend it.
    if(this.localMode==='density'&&!this.recoveryUsed){
      if(r.speed<-.05&&d>this.nearest+.12)this.recoveryDistance=Math.max(this.recoveryDistance??0,d);
      const lateral=Math.abs((r.x-this.nearestPose.x)*Math.sin(heading)-(r.y-this.nearestPose.y)*Math.cos(heading));
      if((this.recoveryDistance!==null&&d<this.recoveryDistance-.08)||
         (r.t-this.lastProgress>5&&lateral>this.planner.radius)){
        this.lastProgress=r.t;
        this.recoveryUsed=true;
      }
    }
    if(r.t-this.lastProgress>5){
      this.cancel('stalled');
      return navStop();
    }
    // Local speed profile: slow down for the next turn, stop at the goal.
    // The vector policy underneath also limits wheel and yaw acceleration.
    const floor=this.floorAt(r);
    const cap=floor?.kind==='ramp' ? .60 : .48;
    const cruise=floor?cap+(.8-cap)*Math.max(0,(floor.gap-.55)/.50):.8;
    const approach=final&&this.localMode==='density' ? 2.15 : 1.65;
    const limit=Math.min(cruise,Math.sqrt(1.75*Math.max(0,d-.06)),d*approach+(final?0:.09));
    // Link eco actions only: drive through a shallow turn, taper the final
    // heading correction. Visibility, stopping and the crossing skill stay fixed.
    const [angle,capYaw,gain,drag]=this.ecoProfile??[.55,.68,2.15,.18];
    const speed=limit*Math.max(0,1-(theta/angle)**2);
    const yaw_rate=Math.max(-capYaw,Math.min(capYaw,gain*error-drag*r.gyro_z));
    this.state=theta>.55?'turning':final&&distance<.65?'approach':'moving';
    const nominal={speed,vy:0,yaw_rate:Math.abs(yaw_rate)<.012?0:yaw_rate};
    if(this.crowd){
      // Preserve a straight corridor when there is too little map clearance
      // for a lateral detour. No actor positions enter this constraint.
      const u=Math.cos(error+r.yaw*Math.PI/180),v=Math.sin(error+r.yaw*Math.PI/180);
      let clearance=Infinity;
      for(let i=0;i<=10;i++){
        const s=Math.min(d,2.4)*i/10;
        clearance=Math.min(clearance,this.planner.clearance({x:r.x+s*u,y:r.y+s*v}));
      }
      this.local.freedom=Math.max(0,Math.min(1,(clearance-.84)/.18));
      // A short intermediate waypoint is not the end of a crossing.
      // Keep turn braking tied to d, but give PPO the remaining trip range.
      if(this.localMode==='density')this.local.tripDistance=distance;
      this.local.blockedBehind=(this.localMode==='people'&&this.local.freedom>.5&&r.t-this.lastProgress>1.3)||!this.planner.visible(r,
        {x:r.x-.5*Math.cos(yaw),y:r.y-.5*Math.sin(yaw)},.08);
    }
    const cmd=this.local?this.local.step(r,error,d,limit,nominal):nominal;
    return this.localMode==='people'?this.local.guard(r,cmd,this.planner):cmd;
  }
}
