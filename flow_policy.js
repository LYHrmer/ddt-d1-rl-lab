import {Range} from './range_policy.js?v=2587ffc6b0dd';
import {initApproach,approach} from './flow_approach.js?v=2587ffc6b0dd';
import {clip} from './quad_policy.js?v=2587ffc6b0dd';
const unit=x=>Math.max(0,Math.min(1,x));
export class Flow extends Range {
  constructor(base,traction,relay,stride,tempo,support,range,flow,feedback=true){
    super(base,traction,relay,stride,tempo,support,range,feedback);
    if(flow?.version!=='D1-flow-web-v1')throw Error('Missing Flow policy');
    this.flow=flow.parameters;
  }
  reset(){
    super.reset();
    initApproach(this);
    this.reach=this.rebound=this.transferMemory=0;
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    const out=super.step(depth,rot,gyro,speed,cmd,action,velocity);
    const g=this.flow;
    if(!this.feedback)return out;
    if(g.approach)approach(this,out,rot,gyro,speed,cmd,g.approach);
    if(!this.activity)return out;
    // Anticipate the load transfer, then carry the correction through touchdown.
    const pitch=Math.atan2(-rot[6],Math.hypot(rot[0],rot[3]));
    const deficit=cmd-speed;
    const dive=unit((-pitch-.052)/.034);
    const swing=this.gate[1]*unit((Math.max(this.flex[2],this.flex[3])-.28)/.08);
    const gap=unit(-this.accel*6)*unit((.58-this.catchup)/.28);
    this.reach=Math.max(.88*this.reach,this.settle);
    // An isolated flexion is common on a normal split. Prioritise interventions
    // after a handover or while horizontal progress is actually disappearing.
    this.transferMemory=Math.max(.91*this.transferMemory,this.catchup,this.settle);
    const urgency=g.progress ? Math.max(unit((this.transferMemory-g.progress[1])/.04),
      unit((g.progress[0]*cmd-speed)/.1)*unit((g.progress[2]-this.activity)/.05)) : 1;
    this.rebound=Math.max(.86*this.rebound,swing*gap*dive*unit((deficit+.04)/.14)*urgency);
    if(this.reach<1e-5)this.reach=0;
    if(this.rebound<1e-5)this.rebound=0;
    for(const [a,w] of [[this.reach,g.front],[this.rebound,g.rear]]){
      if(!a||!w)continue;
      for(const [b,k] of [2,5].entries()){
        for(let j=2*b;j<2*b+2;j++){
          const i=3*j+2;
          const bend=unit(this.flex[j]*3);
          const fold=a*(w[2*b]+bend*w[2*b+1]);
          out.legs[i]=clip(out.legs[i]-fold,.4);
          out.legs[i-1]=clip(out.legs[i-1]+.52*fold+a*w[4+b],.25);
        }
        const drive=w[6]+(1-2*b)*w[7]*this.balance+w[9]*clip(deficit,.6);
        const updated=clip(out.delta[k]+a*drive,5);
        this.assist[b]+=updated-out.delta[k];
        out.delta[k]=updated;
      }
      out.steer=clip(out.steer-a*(w[8]*gyro[2]+w[10]*Math.atan2(rot[3],rot[0])),5);
    }
    return out;
  }
}
