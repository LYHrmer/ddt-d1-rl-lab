// Deterministic PPO mean action. The policy consumes measurements and
// waypoint-relative features only. No map, object ID or contact oracle.
import {navPPOWeights} from './results/nav_ppo/policy.js';

const localSat=x=>Math.max(0,Math.min(1,x));
export function localMean(obs,weights=navPPOWeights){
  if(obs.length!==weights.layers[0].w[0].length)throw Error('PPO observation size mismatch');
  let x=obs;
  for(const [index,{w,b}] of weights.layers.entries()){
    x=w.map((row,i)=>{
      let y=b[i];
      for(let j=0;j<row.length;j++)y+=x[j]*row[j];
      return index===2?y:Math.tanh(y);
    });
  }
  return x;
}

export class DepthPilot {
  constructor(){
    this.memory=[];
    this.stamp=-Infinity;
    this.mix=this.inferences=0;
    this.blind=false;
  }
  // Register returns once per camera frame, including when turning. Velocity
  // and waypoint direction are refreshed at the faster command rate.
  capture(r){
    const depth=r.navDepth,t=r.navDepthTime;
    this.mix=0;
    const pose=r.navDepthPose??[r.x,r.y,r.yaw];
    this.blind=!Number.isFinite(t)||!Number.isFinite(r.t)||t>r.t+1e-6||r.t-t>.24||
      !Array.isArray(pose)||pose.length!==3||!pose.every(Number.isFinite)||
      !Array.isArray(depth)||depth.length!==13||!depth.every(x=>Number.isFinite(x)&&x>=.18&&x<=4);
    if(this.blind)return null;
    if(t<this.stamp)this.memory=[];
    if(t!==this.stamp){
      this.stamp=t;
      const [px,py,deg]=pose;
      const angle=deg*Math.PI/180;
      const x=px+.4075*Math.cos(angle),y=py+.4075*Math.sin(angle);
      for(let j=0;j<13;j++){
        const phi=angle+(j-6)*Math.PI/36,z=depth[j];
        if(z<4)this.memory.push({x:x+z*Math.cos(phi),y:y+z*Math.sin(phi),t});
      }
    }
    return depth;
  }
  observe(r,error,dist){
    const depth=this.capture(r);
    if(!depth)return null;
    const yaw=r.yaw*Math.PI/180;
    // A waypoint turn can keep a previously seen box outside the camera
    // for several seconds. These layouts are static. Never carry a frame
    // across a course reset.
    this.memory=this.memory.filter(p=>r.t-p.t<=8);
    const phi=yaw+error,c=Math.cos(phi),s=Math.sin(phi);
    const obs=[Math.sin(error),Math.cos(error),Math.min(dist/5,1),
      r.speed/.8,r.lateral_speed/.25,r.gyro_z/.7,...depth.map(z=>1-z/4),...Array(11).fill(0)];
    for(const p of this.memory){
      const a=p.x-r.x,b=p.y-r.y,u=a*c+b*s,v=b*c-a*s;
      if(u<-.95||u>3.95||u>dist+.7||Math.abs(v)>1.65)continue;
      const gap=Math.hypot(v,Math.max(-u,u-dist,0));
      // Older partial views may miss the box's far face. Increase the
      // blending radius without prescribing a side or a steering command.
      const margin=.95+.32*localSat((r.t-p.t-1.5)/2);
      this.mix=Math.max(this.mix,localSat((margin-gap)/.24)*localSat((3.95-u)/1.15));
      const weight=localSat((4-u)/3.6)*localSat((u+.95)/.75);
      for(let k=0;k<11;k++)obs[19+k]=Math.max(obs[19+k],weight*localSat(1-Math.abs(v-.25*(k-5))/.38));
    }
    this.mix*=localSat((1.25-Math.abs(error))/.50);
    obs.push(this.mix);
    return obs;
  }
  step(r,error,dist,limit,nominal){
    const obs=this.observe(r,error,dist);
    if(!obs||!obs.every(Number.isFinite)){
      this.blind=true;
      return {speed:0,vy:0,yaw_rate:0};
    }
    if(!this.mix)return nominal;
    const [f,y,w]=localMean(obs);
    this.inferences++;
    const speed=limit*localSat(1.2-Math.abs(error))*(.5+.5*Math.tanh(.58+f));
    return {speed:nominal.speed+this.mix*(speed-nominal.speed),
      vy:this.mix*.24*Math.tanh(y),
      yaw_rate:Math.max(-.68,Math.min(.68,2.15*error-.18*r.gyro_z+this.mix*.96*Math.tanh(w)))};
  }
}
