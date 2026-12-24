// Short-horizon pitch and wheel support residual on the frozen Tempo actor.
import {Tempo} from './tempo_policy.js?v=0863a6f2e8e2';
import {clip} from './quad_policy.js?v=0863a6f2e8e2';
const unit=x=>Math.min(1,Math.max(0,x));

export class Support extends Tempo {
  constructor(base,traction,relay,stride,tempo,support,feedback=true){
    super(base,traction,relay,stride,tempo,feedback);
    if(support?.version!=='D1-support-web-v1')throw Error('Missing Support policy');
    this.su=support.parameters;
  }
  reset(){
    super.reset();
    this.risk=0;
  }
  surface(rear,j,x,lead){
    const p=this.su;
    // A narrow obstacle has a landing behind the rise, and its mate
    // on the other wheel track stays low. Keep long split steps unchanged.
    if(!rear&&this.activity&&p.front){
      const z=t=>this.map.sample(j,x+t);
      const ridge=Math.max(z(.10),z(.14),z(.18),z(.22));
      const end=Math.max(z(-.04),z(.38),z(.42),z(.46),z(.5));
      const across=Math.max(...[.10,.14,.18,.22].map(t=>this.map.sample(1-j,x+t)));
      const brief=unit((ridge-end-p.threshold)/.008)*unit((ridge-across-.018)/.015);
      lead+=p.front*this.handover*brief;
    }
    return super.surface(rear,j,x,lead);
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    const p=this.su,prev=this.balance;
    const out=super.step(depth,rot,gyro,speed,cmd,action,velocity);
    const pitch=Math.atan2(-rot[6],Math.hypot(rot[0],rot[3]));
    const forecast=pitch+.085*gyro[1];
    const pressure=unit(this.balance+.8*(this.balance-prev)+.4);
    const trigger=unit((forecast-p.start)/.032)*pressure;
    this.risk=Math.max(this.risk*.84,trigger);
    if(this.risk<1e-5)this.risk=0;
    // Rebalance with differential hip action only when the front axle
    // carries most of the load and the heading error is still growing.
    const yaw=Math.atan2(rot[3],rot[0]);
    const brace=unit((Math.abs(yaw)-.165)/.024)*unit((this.balance-.72)*8)*unit(Math.sign(yaw)*gyro[2]*2);
    if(brace&&p.brace)for(let j=0;j<2;j++){
      const h=3*j+1;
      const gain=brace*Math.sign(yaw)*(1-2*j);
      out.legs[h]=clip(out.legs[h]+gain*p.brace,.25);
    }
    if(!this.risk)return out;
    const risk=this.risk;
    for(const [b,k] of [2,5].entries()){
      for(let j=2*b;j<2*b+2;j++){
        const i=3*j+2;
        const load=this.feedback?unit(this.force[j]/160):0;
        const flex=b?p.hind:(p.left+(p.bent-p.left)*unit(this.flex[j]*3));
        const fold=risk*(flex+p.load*load);
        out.legs[i]=clip(out.legs[i]-fold,.4);
        out.legs[i-1]=clip(out.legs[i-1]+.48*fold+(b?p.hipR:p.hipF)*risk,.25);
      }
      const val=clip(out.delta[k]+risk*(p.drive+(1-2*b)*this.balance*p.transfer),5);
      this.assist[b]+=val-out.delta[k];
      out.delta[k]=val;
    }
    out.steer=clip(out.steer-risk*p.yaw*gyro[2],5);
    return out;
  }
}
