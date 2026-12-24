// Predict support loss on a changing approach. No global position or course ID.
import {Support} from './support_policy.js?v=aab6a1c1f873';
import {clip} from './quad_policy.js?v=aab6a1c1f873';
const unit=x=>Math.min(1,Math.max(0,x));
export class Range extends Support {
  constructor(base,traction,relay,stride,tempo,support,range,feedback=true){
    super(base,traction,relay,stride,tempo,support,feedback);
    if(range?.version!=='D1-range-web-v1')throw Error('Missing Range policy');
    this.g=range.parameters;
  }
  reset(){
    super.reset();
    this.settle=this.catchup=this.tilt=0;
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    const out=super.step(depth,rot,gyro,speed,cmd,action,velocity);
    if(!this.activity)return out;
    const g=this.g;
    const pitch=Math.atan2(-rot[6],Math.hypot(rot[0],rot[3]));
    const ahead=pitch+.080*gyro[1];
    const brake=unit(-this.accel*5);
    const lift=this.gate[1]*unit((Math.max(this.flex[2],this.flex[3])-.28)/.09);
    this.catchup=Math.max(.88*this.catchup,brake*unit((g.limit-this.activity)/.05)*unit((this.activity-g.start)/.05)*lift*unit((-ahead-.038)/.038));
    this.settle=Math.max(.85*this.settle,brake*unit((this.activity-g.mem)/.05)*unit((ahead-.067)/.035)*unit((this.gate[0]-.75)*4));
    this.tilt=Math.max(.86*this.tilt,brake*unit((ahead-.111)/.035)*unit((.25-this.gate[0])*4));
    if(this.tilt<1e-5)this.tilt=0;
    if(this.settle<1e-5)this.settle=0;
    if(this.catchup<1e-5)this.catchup=0;
    if(!this.settle&&!this.catchup&&!this.tilt)return out;
    for(const [a,w] of [[this.catchup,g.rear],[this.settle,g.front],[this.tilt,g.rough]]){
      if(!a||!w)continue;
      for(const [b,k] of [2,5].entries()){
        for(let j=2*b;j<2*b+2;j++){
          const i=3*j+2, bend=unit(this.flex[j]*3);
          const fold=a*(w[2*b]+bend*w[2*b+1]);
          out.legs[i]=clip(out.legs[i]-fold,.4);
          out.legs[i-1]=clip(out.legs[i-1]+.52*fold+a*w[4+b],.25);
        }
        const updated=clip(out.delta[k]+a*(w[6]+(1-2*b)*w[7]*this.balance),5);
        this.assist[b]+=updated-out.delta[k];
        out.delta[k]=updated;
      }
      out.steer=clip(out.steer-a*w[8]*gyro[2],5);
    }
    return out;
  }
}
