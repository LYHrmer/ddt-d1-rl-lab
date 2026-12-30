// 50 Hz control from depth, inertial and encoder history only. The recurrence
// spans takeoffs, recovery and cruise. No Span option or Pivot gate is latched.
import {Span} from './span_policy.js?v=9de1faf8e293';
import {Prism} from './prism_policy.js?v=9de1faf8e293';
import {Pivot} from './pivot_policy.js?v=9de1faf8e293';
import {NH,RANGE,AMPLITUDE,weights,step,estimate,project,targets} from './cedar_value.js?v=9de1faf8e293';

const clip=(v,b=1)=>Math.max(-b,Math.min(b,v));
const zeros=n=>Array(n).fill(0);

export class Cedar extends Span {
  constructor(net){
    super(net);
    this.modelC=weights(net.cedar);
    this.pred=net.cedar.predict;
    this.latent=zeros(NH);
    this.latest=zeros(16);
    this.fresh=[];
    this.effects=[];
    this.stopTrace=[];
    this.previousGate=this.cue=this.pre=0;
    this.brakeOutput=[0,0];
  }

  observe(view,pos,v,yaw,up){
    Pivot.prototype.sense.call(this,view,pos,yaw,up);
    Prism.prototype.observe.call(this,view,pos,v,yaw,up);
    if(this.start!==null&&this.phase<13)this.preload+=this.pre/.22;
  }

  horizonAdjust(pos,v){
    const adj=super.horizonAdjust(pos,v);
    if(!this.verified)return adj;
    const {motor:w,flow:g}=this.net;
    const h=.57+.045*w[0]+.05*w[1]*(v-2.1)+.018*w[2]*this.relief+adj;
    const available=Math.max(0,this.motion(0)-pos-Math.max(1.08,v*h+.008*g[2]));
    return adj+Math.min(this.cue,available/Math.max(.1,v));
  }

  optics(view,pos,yaw){
    const f=this.phase,tick=this.tick+1;
    if(view&&(f<0||f>=21)&&view.distance>.95&&view.distance<3.62){
      const x=pos+view.front*Math.cos(yaw),last=this.bank.at(-1);
      if(last&&(tick-last[0]>12||Math.abs(x-last[1])>.18))this.bank=[];
      this.bank.push([tick,x,view.height,view.depth,view.landing==='clear']);
      if(this.bank.length>12)this.bank.shift();
    }
    if(this.bank.length&&tick-this.bank.at(-1)[0]>12)this.bank=[];
    const b=this.bank;
    if(!b.length)return zeros(11);
    const [k,p,h,d,clear]=b.at(-1),age=.02*(tick-k);
    const dv=clip((p-b[0][1])/(.02*Math.max(1,k-b[0][0])),.85),dx=p-pos+age*dv;
    const recent=b.slice(-4),bad=recent.filter(a=>a[2]>.135||a[3]>.19).length;
    return [1,age*7,dx-2,(h-.1)*16,(d-.11)*10,dv*1.6,Number(h>.135||d>.19),
      Number(!clear),dx,bad*.5,recent.filter(a=>!a[4]).length*.5];
  }

  inputsC(z,v,r,g,q,dq,y,vy,center){
    const f=this.phase,goal=this.net.goal;
    const roll=Math.atan2(r[7],r[8]),yaw=Math.atan2(r[3],r[0]),pitch=Math.asin(clip(-r[6]));
    const stage=[f<0,f>=0&&f<13,f>=13&&f<19,f>=19&&f<31,f>=31&&f<35,f>=35].map(Number);
    if(z[0])z[8]-=.46+.12*v+v*v/4.55+.47+Math.max(0,-z[5])*.3;
    const x=[1,...stage,Math.max(0,f)/40,(goal-2.1)*4,(goal-v)*7,
      pitch*8,g[1]*.4,yaw*22,g[2]*2,roll*12,g[0]*.44,y*8,vy*6,this.com[0]*10,
      this.relief,this.velocity*2,this.acc*.6,this.shift*9,...z,Number(this.verified),this.previousGate];
    for(const j of [0,8]){
      x.push(((q[j+1]+q[j+5])*.5-.8)*5,((q[j+2]+q[j+6])*.5+1.5)*3,
        (dq[j+2]+dq[j+6])*.04,((dq[j+3]+dq[j+7])*.5-goal*13.79)*.09);
    }
    const room=this.latest.map((v,i)=>(v-center[i])/RANGE[i%4]);
    for(const j of [0,8]){
      for(const i of [1,2,3])x.push((room[j+i]+room[j+i+4])*.5);
      x.push(((this.latest[j+2]+this.latest[j+6])*.5+.40)*2.5);
    }
    return x.map(v=>clip(v,1.5));
  }

  brake(v,rot){
    if(this.reason!=='forecast')return super.brake(v,rot);
    if(!this.braking)this.stopSpeed=Math.max(0,v);
    this.braking++;
    this.veto=true;
    this.stage='brake';
    const after=!!this.events.length;
    const decel=(after ? .065 : .20)*(1+.16*this.brakeOutput[0]);
    this.stopSpeed=Math.max(0,Math.min(this.stopSpeed,v+.09)-decel);
    const u=Math.max(0,13.79*this.stopSpeed+clip(5*(this.stopSpeed-v),1.5));
    const fade=Math.max(0,Math.min(1,(35-this.braking)/12));
    const lean=clip(rot[6]+fade*(.036*this.brakeOutput[1]-(after ? .085 : 0)*this.pitchRate),after ? .17 : .14);
    this.stopTrace.push([this.tick,decel,lean,u]);
    this.rates=[u,u];
    return {delta:[0,0,u,0,0,u],legs:Array(4).fill([0,lean,0]).flat(),steer:0};
  }

  update(view,pos,v,rot,gyro,q,rate,y,vy){
    this.pitchRate=gyro[1];
    const center=estimate(this.pred,q,rate,this.latest);
    const opt=this.optics(view,pos,Math.atan2(rot[3],rot[0])),visible=!!opt[0];
    const x=this.inputsC(opt,v,rot,gyro,q,rate,y,vy,center);
    const [state,output]=step(this.modelC,x,this.latent);
    this.latent=state;
    let gate=clip(Math.max(0,output[0])*2);
    this.cue=.012*gate*Math.max(0,Math.tanh(output[1]));
    this.pre=1.05*gate*Math.tanh(output[2]);
    this.brakeOutput=output.slice(13,15).map(Math.tanh);
    const ready=visible&&(this.start===null||this.phase>=41)&&this.bank.length>=2;
    let decel=ready?Math.max(0,Math.tanh(output[11])):0;
    const hazard=output[12];
    if(!this.reason&&ready&&hazard>0)this.reason='forecast';
    if(this.reason)gate=0;
    const reference=Prism.prototype.update.call(this,view,pos,v,rot,gyro,q,rate,y,vy);
    if(this.start===this.tick)this.bank=[];
    const f=this.phase;
    if(this.veto)gate=decel=0;
    const amp=AMPLITUDE.slice();
    amp[4]=amp[5]=f>=19&&f<32?10:(f<0||f>=35?1.85:2.8);
    if(f<0||f>=12&&f<19)for(let j=0;j<4;j++)amp[j]*=f<0 ? .22 : .38;
    const levels=output.slice(3,11).map(v=>gate*Math.tanh(v));
    if(decel>0)for(const i of [4,5])levels[i]=clip(levels[i]-decel);
    const {cmd,base,issued,raw,u}=levels.some(v=>v!==0)?project(reference,center,levels,amp):
      {cmd:reference,base:targets(reference),issued:targets(reference),raw:zeros(8),u:zeros(8)};
    this.previousGate=gate;
    this.latest=issued;
    this.rates=[(issued[3]+issued[7])*.5,(issued[11]+issued[15])*.5];
    this.effects.push({tick:this.tick,stage:this.stage,gate,visible,lead:this.cue,pre:this.pre,
      index:this.reason==='forecast'?2:Number(decel>0),q:[decel,hazard],u,raw,
      limited:raw.filter((v,i)=>Math.abs(v-u[i])>1e-5).length,base,issued,neutral:center});
    return cmd;
  }
}
