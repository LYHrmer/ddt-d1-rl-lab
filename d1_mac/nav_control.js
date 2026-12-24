import {MotionPilot} from './nav_motion.js';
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
  cancel(state='idle'){
    this.state=state;
    this.active=false;
    this.local=this.localMode==='motion'?new MotionPilot():this.localMode==='ppo'?new DepthPilot():null;
    this.goal=this.invalid=null;
    this.path=[];
    this.result=null;
    this.index=0;
  }
  route(r){
    this.result=this.planner.search(navXY(r),this.goal,this.method);
    const path=this.result.path;
    if(!path)return false;
    this.path=path;
    this.index=1;
    this.lastProgress=r.t;
    this.best=Infinity;
    return true;
  }
  select(r,goal){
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
    this.trace=[navXY(r)];
    this.active=true;
    this.state='moving';
    this.settled=null;
    this.replans=0;
    return true;
  }
  remaining(r){
    if(!this.path.length)return 0;
    let d=navDistance(r,this.path[this.index]);
    for(let i=this.index+1;i<this.path.length;i++)d+=navDistance(this.path[i-1],this.path[i]);
    return d;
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
    const distance=navDistance(r,this.goal);
    // Brake and verify the stationary pose before reporting arrival.
    if(distance<=.095 || (this.state==='braking'&&distance<=.15)){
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
      if(this.planner.surfaces.length&&(j!==this.index+1||navDistance(r,this.path[this.index])>.55))continue;
      if((this.method==='calm'||this.method==='sarsa')&&this.planner.exposure(r,this.path[j])>.06){
        let via=0;
        for(let k=this.index;k<=j;k++)via+=this.planner.exposure(k===this.index?r:this.path[k-1],this.path[k]);
        if(this.planner.exposure(r,this.path[j])>via+.12&&navDistance(r,this.path[this.index])>.16)continue;
      }
      if(this.planner.visible(r,this.path[j],.10)||
         (navDistance(r,this.path[this.index])<.14&&this.planner.visible(r,this.path[j]))){
        this.index=j;
        this.best=Infinity;
        break;
      }
    }
    const final=this.index===this.path.length-1;
    const target=final&&this.planner.visible(r,this.aim)?this.aim:this.path[this.index];
    const d=navDistance(r,this.path[this.index]);
    const delta=Math.atan2(target.y-r.y,target.x-r.x)-r.yaw*Math.PI/180;
    const error=Math.atan2(Math.sin(delta),Math.cos(delta));
    const theta=Math.abs(error);
    // Include heading progress so turning on the spot is not mistaken for a stall.
    const score=d+.55*theta;
    if(score<this.best-.025){this.lastProgress=r.t;this.best=score}
    if(r.t-this.lastProgress>5){
      this.cancel('stalled');
      return navStop();
    }
    // Local speed profile: slow down for the next turn, stop at the goal.
    // The vector policy underneath also limits wheel and yaw acceleration.
    const floor=this.floorAt(r);
    const cap=floor?.kind==='ramp' ? .60 : .48;
    const cruise=floor?cap+(.8-cap)*Math.max(0,(floor.gap-.55)/.50):.8;
    const limit=Math.min(cruise,Math.sqrt(1.75*Math.max(0,d-.06)),d*1.65+(final?0:.09));
    const speed=limit*Math.max(0,1-(theta/.55)**2);
    const yaw_rate=Math.max(-.68,Math.min(.68,2.15*error-.18*r.gyro_z));
    this.state=theta>.55?'turning':final&&distance<.65?'approach':'moving';
    const nominal={speed,vy:0,yaw_rate:Math.abs(yaw_rate)<.012?0:yaw_rate};
    return this.local?this.local.step(r,error,d,limit,nominal):nominal;
  }
}
