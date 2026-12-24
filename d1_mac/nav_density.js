// Range-only pedestrian speed control. The static map masks mapped returns
// such as columns. No pedestrian IDs, positions, counts or schedules enter.
import {MotionPilot} from './nav_motion.js';
import {localMean} from './nav_ppo.js';
import {navDensityWeights} from './results/nav_density/policy.js';

const densitySat=x=>Math.max(0,Math.min(1,x));
export class DensityPilot extends MotionPilot {
  constructor(map){
    super(navDensityWeights);
    this.map=map;
    this.freedom=1;
    this.density=this.risk=0;
    this.scanTime=-Infinity;
  }
  observe(r,error,dist){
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
    if(!this.mix)return nominal;
    const [f,y,w]=localMean(obs,this.weights);
    this.inferences++;
    const speed=(limit+.4)*(.5+.5*Math.tanh(.18+f))-.4;
    const gain=this.freedom*this.mix*this.steer*(this.reflected?-1:1);
    return {speed:nominal.speed*(1-this.mix)+this.mix*(this.blockedBehind?Math.max(0,speed):speed),
      vy:gain*.24*Math.tanh(y),
      yaw_rate:Math.max(-.68,Math.min(.68,2.15*error-.18*r.gyro_z+gain*.96*Math.tanh(w)))};
  }
}
