// Command variation and load-dependent axle handovers over the frozen Stride policy.
// The driver alone knows the requested sequence, not the policy.
import {Stride} from './stride_policy.js?v=3171dd1f2849';
import {clip} from './quad_policy.js?v=3171dd1f2849';

export class Tempo extends Stride {
  constructor(base,traction,relay,stride,tempo,feedback=true){
    super(base,traction,relay,stride,feedback);
    if(tempo?.version!=='D1-tempo-web-v1')throw Error('Missing Tempo policy');
    this.p=tempo.parameters;
  }
  reset(){
    super.reset();
    this.activity=this.accel=this.handover=0;
  }
  surface(rear,j,x,lead){
    const p=this.p,sign=rear?-1:1,b=+rear;
    const side=this.gate[b]*this.low[2*b+j];
    const shift=(rear?p.rear:p.front)+side*(rear?p.lowRear:p.lowFront)+sign*p.load*this.balance;
    const stagger=rear ? this.handover*p.trail*side : 0;
    const correction=stagger + this.activity*shift+this.accel*(rear?p.rearAccel:p.frontAccel);
    return super.surface(rear,j,x,lead+correction);
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    const delta=(cmd-(this.lastCmd??cmd))/.16;
    // Longer memory than the baseline's steering transient. A 50 Hz loop
    // decays command magnitude and direction with an approximately 2 s time constant.
    this.activity=Math.min(1,.99*this.activity+Math.abs(delta));
    this.accel=clip(.99*this.accel+delta,1);
    // The support correction is only needed while carrying a change in
    // commanded pace. Fade out continuously as the history returns to zero.
    this.handover=Math.min(1,10*this.activity);
    const out=super.step(depth,rot,gyro,speed,cmd,action,velocity);
    const p=this.p;
    // Transfer weight from the low rear only when its front partner is loaded.
    if(this.feedback && p.fold && this.handover){
      for(let j=0;j<2;j++){
        const support=Math.min(1,Math.max(0,(this.force[j]-20)/120));
        const phase=this.gate[1]*this.low[j+2]*Math.min(1,Math.max(0,this.flex[j+2]*10));
        const lift=this.handover*p.fold*phase*support;
        const k=3*(j+2);
        out.legs[k+1]=clip(out.legs[k+1]+p.hip*lift,.25);
        out.legs[k+2]=clip(out.legs[k+2]-lift,.4);
      }
    }
    if(!this.activity)return out;
    const active=this.activity*Math.min(1,3*Math.max(...this.flex.map(Math.abs)));
    for(const [b,k] of [2,5].entries()){
      const shift=(1-2*b)*p.transfer*this.balance+p.push*clip(cmd-speed,.6);
      const updated=clip(out.delta[k]+active*shift,5);
      this.assist[b]+=updated-out.delta[k];
      out.delta[k]=updated;
      for(const i of [2*b,2*b+1]){
        const h=3*i+1;
        out.legs[h]=clip(out.legs[h]+this.activity*this.flex[i]*(b?p.hipRear:p.hipFront),.25);
      }
    }
    return out;
  }
}
