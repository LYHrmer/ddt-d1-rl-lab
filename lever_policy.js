// Re-evaluate the same measured prefix before the push. The unmodified
// Span proposals are retained for comparison and cannot latch a stop here.
import {Span} from './span_policy.js?v=ff81ad46d6cf';
import {evaluate,validate} from './lever_value.js?v=ff81ad46d6cf';

export const options=[[0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,-10.0,34.0],[0.88,0.006,-0.045,-0.012,-0.015,-8.0,36.0],[1.72,0.018,-0.12,-0.012,-0.016,-8.0,37.0],[-0.74,0.008,-0.04,0.0,-0.018,-8.0,36.0],[0.05,0.035,-0.245,-0.01,-0.03,-7.0,38.0],[0.3,-0.057,-0.185,0.012,-0.018,-8.0,36.0]];

export class Lever extends Span {
  constructor(net){
    super(net);
    validate(net.lever,options.length);
    this.extra=net.lever;
    this.effects=[];
    this.executed=[];
    this.modify=0;
  }

  decide(x,stage,tick){
    const decision=evaluate(this.extra,x,stage);
    this.effects.push({tick,stage,x,...decision});
    return decision.index;
  }

  plan(stage,now){
    super.plan(stage,now);
    const proposal=this.plans.at(-1);
    if(this.option===6){
      this.option=0;
      for(let k=1;k<6;k++)
        if(proposal.pred[k].at(-1)>proposal.pred[this.option].at(-1))this.option=k;
    }
    if(stage!=='approach'){
      this.executed.push(this.option);
      return;
    }
    const samples=this.bank.slice(-4),h=samples.map(row=>row[2]),d=samples.map(row=>row[3]);
    const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
    const x=[this.net.goal,now[6],now[1],now[4],Math.abs(now[0]),proposal.x[20],proposal.x[21],
      Math.min(...h),Math.max(...h),avg(h),Math.min(...d),Math.max(...d),avg(d),h.at(-1),d.at(-1),
      proposal.x[25],samples.length,Number(!!this.events.length),Number(proposal.index===6),Number(samples.at(-1)[4])];
    const action=this.decide(x,'brake',this.tick+1);
    if(action===1)this.option=5;
    if(action===2)this.option=6;
    this.effects.at(-1).option=this.option;
    this.executed.push(this.option);
  }

  observe(view,pos,v,yaw,up){
    super.observe(view,pos,v,yaw,up);
    if(this.start===null||this.reason)return;
    const age=this.tick-this.start;
    if(!age)this.modify=0;
    if(age===8){
      const {decision,early}=this.events.at(-1),z=early.pred[early.index],[h,d]=this.seen.at(-1);
      const x=[...this.inputs(pos,v),...decision.pred[decision.index],z[0],z[1],z[3],
        this.phase,this.shift,this.net.goal,v,this.velocity,this.acc,
        this.motion(.38)-pos-.38*v,this.motion(.60)-pos-.60*v,
        pos-this.origin,h,d,this.updates,this.pick];
      this.modify=this.decide(x,'load',this.tick);
    }
    if(age>=8&&this.phase<13)this.preload+=options[this.modify][0]/.22;
  }

  update(...inputs){
    const cmd=super.update(...inputs),f=this.phase;
    if(!this.modify||this.veto)return cmd;
    const [,sr,kr,sf,kf,trim,end]=options[this.modify];
    if(f>=21&&f<end){
      const gate=Math.min(1,(f-21)/5,(end-f)/4);
      for(let j=0;j<4;j++){
        cmd.legs[3*j+1]+=(j<2?sf:sr)*gate;
        cmd.legs[3*j+2]+=(j<2?kf:kr)*gate;
      }
      if(f<31)for(const j of [2,5])cmd.delta[j]+=trim*gate;
      this.rates=[cmd.delta[2],cmd.delta[5]];
    }
    return cmd;
  }
}
