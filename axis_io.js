// Axis: sensor and actuator boundary. The controller has no Physics handle.
import {Axis} from './axis_policy.js?v=03e9e76626d2';
import {AxisEstimator} from './axis_sensor.js?v=03e9e76626d2';
import {detect} from './axis_vision.js?v=03e9e76626d2';

export class AxisController {
  constructor(weights){
    this.est=new AxisEstimator(1);
    this.policy=new Axis(weights);
    this.hud={};
  }
  sample(data){
    this.est.push(AxisEstimator.sample(data));
  }
  command(readDepth,stop=false){
    const p=this.policy,e=this.est,expose=!p.veto&&p.tick%3===0;
    const view=expose?detect(readDepth,e.rot,this.hud):null;
    if(expose)this.hud.distance=view?.distance??null;
    if(stop&&!p.veto)p.reason='manual';
    return p.update(view,e.travel[0],e.speed,e.rot,e.gyro,e.q,e.rate,e.travel[1],e.velocity[1]);
  }
}

const clamp=(x,b)=>Math.min(b,Math.max(-b,x));
const rest=[0,.8,-1.5,0],limit=[.25,.25,.40,34];

// Physical targets on the one-step command queue. The PD loop re-reads
// joint channels at 250 Hz instead of peeking at generalized coordinates.
export function targets({legs,delta,steer=0}={}){
  const u=new Float64Array(16);
  if(!legs&&!delta)return u;
  for(let j=0;j<4;j++){
    const k=4*j,i=j<2?0:3;
    for(let l=0;l<3;l++)u[k+l]=clamp(legs[3*j+l],limit[l]);
    u[k+3]=clamp(delta[i+2]+(j%2?steer:-steer),limit[3]);
  }
  if(!u.every(Number.isFinite))throw Error('Invalid Axis command');
  return u;
}

export function servo(data,u){
  const [q,v]=AxisEstimator.encoders(data);
  return u.map((a,j)=>j%4===3?clamp(.5*(a-v[j]),4):
    clamp(450*(rest[j%4]+a-q[j])-12*v[j],80));
}
