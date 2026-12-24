// Range-only pedestrian speed control. The static map masks mapped returns
// such as columns. No pedestrian IDs, positions, counts or schedules enter.
import {RearScan} from './nav_rear.js';
import {MotionPilot} from './nav_motion.js';
import {localMean} from './nav_ppo.js';
import {navDensityWeights} from './results/nav_density/policy.js';

const densitySat=x=>Math.max(0,Math.min(1,x));
export class DensityPilot extends MotionPilot {
  constructor(map){
    super(navDensityWeights);
    this.map=map;
    this.rear=new RearScan();
    this.freedom=1;
    this.density=this.risk=0;
    this.scanTime=-Infinity;
  }
  observe(r,error,dist){
    this.rear.update(r);
    const elapsed=r.t-(this.controlTime??-Infinity);
    this.controlTime=r.t;
    this.elapsed=elapsed>0&&elapsed<.25?elapsed:Infinity;
    this.rearMargin=this.rear.nearest;
    this.rearLimited=false;
    const obs=super.observe(r,error,dist);
    if(!obs)return null;
    obs[2]=Math.min((this.tripDistance??dist)/5,1);
    const t=r.navDepthTime;
    if(t!==this.scanTime){
      const [x,y,deg]=r.navDepthPose??[r.x,r.y,r.yaw],yaw=deg*Math.PI/180;
      const u=x+.4075*Math.cos(yaw),v=y+.4075*Math.sin(yaw);
      let range=4,occupied=0;
      for(let j=0;j<13;j++){
        const z=r.navDepth[j],phi=yaw+(j-6)*Math.PI/36;
        const p={x:u+z*Math.cos(phi),y:v+z*Math.sin(phi)};
        if(z===4||this.map.clearance(p)<.14||z*Math.cos(phi-yaw-error)+.4075*Math.cos(error)>dist+.48)continue;
        occupied+=densitySat((3.6-z)/1.6)/13;
        range=Math.min(range,z);
      }
      const dt=t>this.scanTime?t-this.scanTime:Infinity;
      const closing=dt>.24?0:densitySat((this.range-range)/dt/1.65);
      const risk=densitySat((2.16-range+.76*closing)/1.84);
      this.density=Math.max(occupied,this.density*Math.exp(-dt/.44));
      this.risk=Math.max(risk,this.risk*Math.exp(-dt/.51));
      this.scanTime=t;
      this.range=range;
      this.features=[occupied,this.density,closing,risk,this.risk,1-range/4];
    }
    obs.push(this.freedom,...this.features);
    return obs;
  }
  step(r,error,dist,limit,nominal){
    const obs=this.observe(r,error,dist);
    if(!obs||!obs.every(Number.isFinite)){
      this.blind=true;
      return {speed:0,vy:0,yaw_rate:0};
    }
    if(!this.mix)return this.project(r,limit,nominal);
    const [f,y,w]=localMean(obs,this.weights);
    this.inferences++;
    const speed=(limit+.4)*(.5+.5*Math.tanh(.18+f))-.4;
    const gain=this.freedom*this.mix*this.steer*(this.reflected?-1:1);
    return this.project(r,limit,{speed:nominal.speed*(1-this.mix)+this.mix*(this.blockedBehind?Math.max(0,speed):speed),
      vy:gain*.24*Math.tanh(y),
      yaw_rate:Math.max(-.68,Math.min(.68,2.15*error-.18*r.gyro_z+gain*.96*Math.tanh(w)))});
  }
  project(r,limit,cmd){
    // Ease acceleration after the last foreground return leaves the image.
    // A clear central cone does not yet rule out a second lateral entrant.
    if(this.features[0]===0&&this.risk>0&&cmd.speed>this.lastSpeed){
      const a=1-Math.exp(-this.elapsed/(.32*this.steer));
      cmd.speed=this.lastSpeed+a*(cmd.speed-this.lastSpeed);
    }
    const out=this.rear.constrain(r,cmd,this.freedom,this.map.radius??.62,limit);
    this.lastSpeed=out.speed;
    this.rearLimited=Math.hypot(out.speed-cmd.speed,out.vy-cmd.vy)>1e-5;
    return out;
  }
}
