// Continuous axle coordination residual over the frozen contact-feedback actor.
// Inputs are odometry-aligned camera strips, measured wheel loads and body motion.
import {Traction} from './traction_policy.js?v=484278b7648e';
import {axle,clip} from './quad_policy.js?v=484278b7648e';
const unit=x=>Math.max(0,Math.min(1,x));

export class Relay extends Traction {
  constructor(base,traction,relay,feedback=true){
    super(base,relay.prior??traction,feedback);
    if(relay?.version!=='D1-relay-web-v1')throw Error('Missing relay policy');
    this.r=relay.parameters;
  }
  reset(){
    super.reset();
    this.gate=[0,0];
    this.assist=[0,0];
    this.low=[0,0,0,0];
  }
  sense(){
    super.sense();
    for(let b=0;b<2;b++){
      const x=axle[2*b],m=this.map;
      const rise=[0,1].map(j=>{
        const back=m.sample(j,x-.12);
        return Math.max(...[0,.04,.08,.12,.16,.20,.24,.28].map(t=>m.sample(j,x+t)))-back;
      });
      const both=unit((Math.min(...rise)-.008)/.008);
      const split=both*unit((Math.max(...rise)-.027)/.015)*unit((Math.abs(rise[0]-rise[1])-.01)/.012);
      this.gate[b]=Math.max(split,.86*this.gate[b]);
      for(const j of [0,1])this.low[2*b+j]=unit((rise[1-j]-rise[j])/.02);
    }
  }
  surface(rear,j,x,lead){
    const b=+rear,r=this.r;
    const shift=(rear?r.rear:r.front)-this.low[2*b+j]*(rear?r.lowRear:r.lowFront);
    const adjusted=Math.max(.025,Math.min(.28,lead+shift*this.gate[b]));
    return super.surface(rear,j,x,adjusted);
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    const out=super.step(depth,rot,gyro,speed,cmd,action,velocity);
    const r=this.r,g=Math.max(...this.gate);
    for(let i=0;i<4;i++){
      const k=3*i+1;
      out.legs[k]=clip(out.legs[k]+this.gate[i>>1]*this.flex[i]*(i<2?r.hipF:r.hipR),.25);
    }
    const push=g*(r.push+r.drive*clip(cmd-speed,.6));
    for(const [i,j] of [2,5].entries()){
      const updated=clip(out.delta[j]+push,5);
      this.assist[i]=updated-out.delta[j];
      out.delta[j]=updated;
    }
    return out;
  }
}
