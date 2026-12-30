// Span predicts from depth, inertial and encoder history before each command.
import {Prism} from './prism_policy.js?v=6c6263857a98';
import {evaluate,validate} from './span_value.js?v=6c6263857a98';

const clip=(x,b=1)=>Math.max(-b,Math.min(b,x));
// Filled with the Python action table during the build.
export const options=[[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,-4.0,0.36,1.0,0.0],[0.016,-0.034,-0.02,-0.054,-3.0,0.52,1.3,-0.045],[-0.014,0.053,-0.024,-0.032,-4.0,0.62,1.6,0.025],[0.02,0.016,-0.028,-0.044,-6.0,0.43,1.4,-0.075],[0.0,0.0,0.0,0.0,-2.0,0.65,1.9,-0.115],[0.0,0.0,0.0,0.0,-2.0,0.65,1.9,-0.115]];
const stop=options.length-1;

export function sensors(v,r,gyro,q,rate,vy){
  const x=[Math.atan2(r[7],r[8]),Math.asin(clip(-r[6])),Math.atan2(r[3],r[0]),...gyro,v,vy];
  for(let i=0;i<16;i+=4)x.push(q[i],q[i+1],q[i+2],rate[i+3]);
  return x;
}

export class Span extends Prism {
  constructor(net){
    super(net);
    validate(net.span,options.length);
    this.span=net.span;
    this.relief=0;
    this.plans=[];
    this.bank=[];
    this.air=this.land=false;
    this.option=0;
    this.last=-99;
    this.history=[];
    this.airinput=Array(12).fill(0);
  }

  brake(v,r){
    if(this.reason!=='forecast'||!this.events.length)return super.brake(v,r);
    if(!this.braking)this.stopSpeed=Math.max(0,v);
    this.braking++;
    this.veto=true;
    this.stage='brake';
    this.stopSpeed=Math.max(0,Math.min(this.stopSpeed,v+.09)-.065);
    const u=Math.max(0,13.79*this.stopSpeed+clip(5*(this.stopSpeed-v),1.5));
    const fade=Math.max(0,Math.min(1,(35-this.braking)/12));
    const lean=clip(r[6]-.085*this.pitchRate*fade,.17);
    this.rates=[u,u];
    return {delta:[0,0,u,0,0,u],legs:Array(4).fill([0,lean,0]).flat(),steer:0};
  }

  horizonAdjust(pos,v){
    const adj=super.horizonAdjust(pos,v);
    if(!this.verified)return adj;
    const {motor:w,flow:g}=this.net;
    const h=.57+.045*w[0]+.05*w[1]*(v-2.1)+.018*w[2]*this.relief+adj;
    const trigger=v*h+.008*g[2],d=this.motion(0)-pos-trigger;
    if(d>0&&d<.013&&this.motion(.02)-pos-.02*v<trigger-.030)
      return adj+(d+.0001)/Math.max(v,1);
    return adj;
  }

  context(stage,now){
    const b=this.bank;
    let age=1,dx=0,dv=0,h=0,d=0,clear=false;
    if(b.length){
      const [k,x,height,depth,safe]=b.at(-1);
      age=(this.tick+1-k)*.02;
      dx=x-this.distance;
      dv=clip((x-b[0][1])/(.02*Math.max(1,k-b[0][0])));
      h=height;d=depth;clear=safe;
    }
    const high=b.slice(-4).filter(a=>a[2]>.135||a[3]>.19).length;
    const old=this.history.at(-6)??now;
    return [...['air','land','approach'].map(s=>Number(stage===s)),
      this.net.goal,this.phase,this.shift,this.velocity,this.acc,this.relief,this.pick,
      ...this.memory,...this.support,this.y,age,dx,dv,h,d,Number(clear),high,b.length,
      ...now,...old,...this.airinput];
  }

  plan(stage,now){
    const x=this.context(stage,now),choice=evaluate(this.span,x);
    this.last=this.tick+1;
    this.option=choice.index;
    this.plans.push({tick:this.last,stage,x,...choice});
  }

  update(view,pos,v,rot,gyro,q,rate,y,vy){
    this.distance=pos;
    this.pitchRate=gyro[1];
    this.y=y;
    let f=this.phase;
    const now=sensors(v,rot,gyro,q,rate,vy);
    this.history.push(now);
    if(this.history.length>8)this.history.shift();
    if(this.reason)return super.update(view,pos,v,rot,gyro,q,rate,y,vy);
    const tick=this.tick+1;
    if((f<0||f>=21)&&view&&view.distance>1.65&&view.distance<3.62){
      const x=pos+view.front*Math.cos(now[2]),last=this.bank.at(-1);
      if(last&&(tick-last[0]>12||Math.abs(x-last[1])>.18))this.bank=[];
      this.bank.push([tick,x,view.height,view.depth,view.landing==='clear']);
      if(this.bank.length>12)this.bank.shift();
    }
    if(this.bank.length&&tick-this.bank.at(-1)[0]>12)this.bank=[];
    if(f>=21&&!this.air){
      this.air=true;
      this.plan('air',now);
    }else if(f>=34&&!this.land){
      this.land=true;
      this.plan('land',now);
    }else if((f<0||f>=41)&&this.bank.length>=2&&tick-this.last>=8&&view&&
             view.distance>1.68&&view.distance<3.05){
      this.plan('approach',now);
    }
    if(this.option===stop&&(f<0||f>=41))this.reason='forecast';
    const cmd=super.update(view,pos,v,rot,gyro,q,rate,y,vy);
    if(this.veto)return cmd;
    f=this.phase;
    if(f===0){
      this.option=0;
      this.air=this.land=false;
      this.bank=[];
    }
    if(this.start!==null&&this.tick-this.start===8){
      const z=this.events.at(-1).decision,r=z.pred[z.index];
      this.airinput=[...r.slice(0,11),r[15]];
    }
    if(!this.option)return cmd;
    const {goal}=this.net,a=cmd.delta,z=options[this.option];
    const [,,,,trim,soft,gain,offset]=z;
    if(f>=21&&f<35){
      const env=Math.min(1,(f-21)/3,(35-f)/3);
      for(let leg=0;leg<4;leg++){
        const axle=leg<2?0:1;
        cmd.legs[3*leg+1]+=env*z[axle];
        cmd.legs[3*leg+2]+=env*z[axle+2];
      }
      if(f<31)for(const j of [2,5])a[j]+=trim*env;
    }
    if(f>=34){
      const beta=soft*Math.min(1,(f-34)/8);
      for(let i=0;i<12;i++)if(i%3!==0)cmd.legs[i]*=1-beta;
      for(const j of [2,5]){
        a[j]+=gain*clip(6*(goal-v),1.5);
        if(f>=41)a[j]=(1-soft)*a[j]+soft*(13.79*goal+.4+clip(12*(goal-v),2));
      }
    }else if(f<0){
      const taper=this.bank.length?clip((this.bank.at(-1)[1]-pos-1.33)*1.6):0;
      const dv=offset*Math.max(0,taper);
      for(const j of [2,5])a[j]+=13.79*dv+gain*clip((goal+dv-v)*7,1.1);
    }
    this.rates=[a[2],a[5]];
    return cmd;
  }
}
