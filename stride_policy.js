// Camera preview, speed-change history and low-pass wheel loads. The policy
// receives neither the identity of a route nor its upcoming command schedule.
import {Relay} from './relay_policy.js?v=1f22aeeb2e84';
import {clip} from './quad_policy.js?v=1f22aeeb2e84';

export class Stride extends Relay {
  constructor(base,traction,relay,stride,feedback=true){
    super(base,traction,relay,feedback);
    if(stride?.version!=='D1-stride-web-v1')throw Error('Missing Stride policy');
    this.s=stride.parameters;
  }
  reset(){
    super.reset();
    this.lastCmd=null;
    this.change=this.balance=0;
  }
  surface(rear,j,x,lead){
    const s=this.s,split=this.gate[+rear];
    const correction=rear?s.rear*split:s.rock+(s.split-s.rock)*split;
    const load=rear?-this.balance:this.balance;
    return super.surface(rear,j,x,lead+correction+s.load*load+s.change*this.change);
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    this.change=clip(.96*this.change+(cmd-(this.lastCmd??cmd))/.16,1);
    this.lastCmd=cmd;
    const [lf,rf,lr,rr]=this.force;
    const load=this.feedback?clip((lf+rf-lr-rr)/400,1):0;
    this.balance+=.3*(load-this.balance);
    const out=super.step(depth,rot,gyro,speed,cmd,action,velocity);
    const active=Math.min(1,3*Math.max(...this.flex.map(Math.abs)));
    const transfer=active*this.balance*this.s.transfer*Math.abs(this.change);
    for(const [i,k] of [2,5].entries()){
      const updated=clip(out.delta[k]+(1-2*i)*transfer,5);
      this.assist[i]+=updated-out.delta[k];
      out.delta[k]=updated;
    }
    return out;
  }
}
