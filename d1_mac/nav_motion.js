// Depth history residual. The input is deliberately independent of the
// scene generator. Each time band is projected into today's waypoint frame.
import {DepthPilot,localMean} from './nav_ppo.js';
import {navMotionWeights} from './results/nav_motion/policy.js';
import {navPeopleWeights} from './results/nav_people/policy.js';

const motionSat=x=>Math.max(0,Math.min(1,x));
export class MotionPilot extends DepthPilot {
  constructor(weights=navMotionWeights){
    super();
    this.weights=weights;
  }
  observe(r,error,dist){
    if(r.t<this.lastTime||r.navDepthTime<this.stamp){
      this.lastTime=this.reflected=undefined;
      this.memory=[];
      this.stamp=-Infinity;
    }
    const depth=this.capture(r);
    this.steer=0;
    if(!depth||![r.x,r.y,r.yaw,r.speed,r.lateral_speed,r.gyro_z,error,dist].every(Number.isFinite))return null;
    const heading=r.yaw*Math.PI/180+error,c=Math.cos(heading),s=Math.sin(heading);
    // A wall behind a stopping point can fill the camera but is outside
    // the segment being controlled. Clip both raw and history channels.
    const [px,py,deg]=r.navDepthPose??[r.x,r.y,r.yaw];
    const phi=deg*Math.PI/180-heading;
    const offset=(px-r.x)*c+(py-r.y)*s+.4075*Math.cos(phi);
    const ranges=depth.map((z,i)=>offset+z*Math.cos(phi+(i-6)*Math.PI/36)>dist+.48?0:1-z/4);
    // Filter the high-frequency wheel-leg gait ripple before inference.
    const rates=[r.speed/.8,r.lateral_speed/.25,r.gyro_z/.7];
    const alpha=this.lastTime==null||r.t<this.lastTime?1:1-Math.exp((this.lastTime-r.t)/.11);
    this.rates=rates.map((v,i)=>alpha===1?v:this.rates[i]+alpha*(v-this.rates[i]));
    this.lastTime=r.t;
    const obs=[Math.sin(error),Math.cos(error),Math.min(dist/5,1),
      ...this.rates,...ranges,...Array(65).fill(0)];
    this.memory=this.memory.filter(p=>r.t-p.t<=2.65);
    for(const p of this.memory){
      const a=p.x-r.x,b=p.y-r.y,u=a*c+b*s,v=b*c-a*s,age=r.t-p.t;
      if(u<-.85||u>4.1||u>dist+.48||Math.abs(v)>2.25)continue;
      const slice=age<.16?0:age<.46?1:age<.86?2:age<1.46?3:4;
      const weight=motionSat((4.2-u)/3.9)*motionSat((u+.85)/.65);
      this.steer=Math.max(this.steer,motionSat((2.65-age)/.7)*motionSat((u+.85)/.7));
      for(let k=0;k<13;k++){
        const j=19+slice*13+k;
        obs[j]=Math.max(obs[j],weight*motionSat(1-Math.abs(v-.30*(k-6))/.44));
      }
    }
    this.mix=motionSat((dist-.45)/.60)*motionSat((1.1-Math.abs(error))/.45);
    // Keep the first asymmetric return on the same side of the network's
    // input. Reflect the entire encounter, not individual scans: changing
    // frame midway would reverse the apparent direction of motion.
    if(!this.steer)this.reflected=undefined;
    else if(this.reflected===undefined){
      this.reflected=ranges.reduce((sum,z,i)=>sum+z*(i-6),0)>0;
    }
    if(this.reflected){
      for(const k of [0,4,5])obs[k]*=-1;
      for(let j=6;j<83;j+=13)for(let k=0;k<6;k++){
        [obs[j+k],obs[j+12-k]]=[obs[j+12-k],obs[j+k]];
      }
    }
    return obs;
  }
  step(r,error,dist,limit,nominal){
    const obs=this.observe(r,error,dist);
    if(!obs||!obs.every(Number.isFinite)){
      this.blind=true;
      return {speed:0,vy:0,yaw_rate:0};
    }
    if(!this.mix)return nominal;
    const [f,y,w]=localMean(obs,this.weights);
    this.inferences++;
    const speed=limit*motionSat(1.2-Math.abs(error))*(.5+.5*Math.tanh(.1+f));
    const gain=this.mix*this.steer*(this.reflected?-1:1);
    return {speed:nominal.speed+this.mix*(speed-nominal.speed),
      vy:gain*.24*Math.tanh(y),
      yaw_rate:Math.max(-.68,Math.min(.68,2.15*error-.18*r.gyro_z+gain*.96*Math.tanh(w)))};
  }
}

// Distinct type so switching policies discards the old controller state.
export class PeoplePilot extends MotionPilot {
  constructor(){
    super(navPeopleWeights);
    this.freedom=1;
  }
  // A new return entering from outside the camera frustum may already be
  // inside the stopping horizon. Only use measured points and static map
  // clearance. Don't react to mapped furniture or count the same scan twice.
  guard(r,cmd,map){
    this.protecting=false;
    if(this.blind)return cmd;
    const t=r.navDepthTime;
    if(t!==this.guardTime){
      const [x,y,deg]=r.navDepthPose??[r.x,r.y,r.yaw];
      const yaw=deg*Math.PI/180,ax=x+.4075*Math.cos(yaw),ay=y+.4075*Math.sin(yaw);
      let range=4;
      for(const p of this.memory){
        if(p.t===t&&map.clearance(p)>.14)range=Math.min(range,Math.hypot(p.x-ax,p.y-ay));
      }
      if(t<this.guardTime||t-this.guardTime>.24)this.yieldUntil=this.retreatUntil=0;
      else if(this.guardTime!=null){
        const sudden=range<1.62&&this.lastRange>2.1;
        if(sudden&&this.freedom>=.5)this.yieldUntil=t+.9;
        const closing=(this.lastRange-range)/(t-this.guardTime)-this.rates[0]*.8;
        if(this.freedom<.5&&range<1.11&&this.lastRange<1.68&&closing>.38){
          if(!(t<this.retreatUntil))this.retreatStart=t;
          this.retreatUntil=t+.52;
        }
      }
      this.guardTime=t;
      this.lastRange=range;
    }
    this.protecting=t<this.retreatUntil||t<this.yieldUntil;
    if(t<this.retreatUntil){
      const stop=this.blockedBehind||t-this.retreatStart>=2.1;
      return {speed:stop?0:-.43,vy:0,yaw_rate:0};
    }
    if(t<this.yieldUntil)return {speed:0,vy:0,yaw_rate:0};
    return cmd;
  }
  observe(r,error,dist){
    const obs=super.observe(r,error,dist);
    if(obs)obs.push(this.freedom);
    return obs;
  }
  step(r,error,dist,limit,nominal){
    const obs=this.observe(r,error,dist);
    if(!obs||!obs.every(Number.isFinite)){
      this.blind=true;
      return {speed:0,vy:0,yaw_rate:0};
    }
    const room=obs.at(-1),cap=Math.min(limit,.29+.13*room,.36);
    if(!this.mix)return {...nominal,speed:Math.min(nominal.speed,cap)};
    const [f,y,w]=localMean(obs,this.weights);
    this.inferences++;
    const closest=Math.max(...obs.slice(6,19));
    const back=this.blockedBehind?0:.4*motionSat((closest*4-2.60)/.65);
    const speed=(.5+.5*Math.tanh(.45+f))*(cap+back)-back;
    const gain=room*this.mix*this.steer*(this.reflected?-1:1);
    return {speed:Math.min(cap,nominal.speed)*(1-this.mix)+this.mix*speed,
      vy:gain*.24*Math.tanh(y),
      yaw_rate:Math.max(-.68,Math.min(.68,2.15*error-.18*r.gyro_z+gain*.96*Math.tanh(w)))};
  }
}
