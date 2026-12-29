// Pivot sees the same sensor packets, optical tracks and past decisions as
// pivot_policy.py. No terrain or rollout labels enter either policy head.
import {Span} from './span_policy.js?v=824bb051ab4b';
import {unpack,step,approach,critic,NH} from './pivot_value.js?v=824bb051ab4b';

const clip=(v,b=1)=>Math.max(-b,Math.min(b,v));
const zeros=()=>Array(8).fill(0);

export class Pivot extends Span {
  constructor(net){
    super(net);
    this.extra=net.pivot;
    this.modelP=unpack(net.pivot);
    this.latent=Array(NH).fill(0);
    this.effects=[];
    this.fresh=[];
    this.motor=zeros();
    this.brakeChoice=0;
    this.previousGate=0;
    this.stopTrace=[];
    this.interval=this.anchor=this.advantage=null;
    this.decisionLog=[];
    this.riskDistance=this.riskRate=0;
  }

  plan(stage,now){
    super.plan(stage,now);
    const p=this.plans.at(-1);
    // Keep the Span forecast intact for the readout. Pivot owns braking.
    if(this.option===6)this.option=p.pred.slice(0,6).reduce((k,row,j)=>row.at(-1)>p.pred[k].at(-1)?j:k,0);
    if(stage!=='approach')return;
    const samples=this.bank.slice(-4);
    const mean=j=>samples.reduce((s,e)=>s+e[j],0)/samples.length;
    const x=[1,p.x[25]/4,Math.max(0,(mean(2)-.135)*16),Math.max(0,(mean(3)-.190)*16)];
    const q=approach(this.extra.brake,x),index=q.indexOf(Math.max(...q));
    this.brakeChoice=index;
    this.riskDistance=p.x[20];
    this.riskRate=p.x[21];
    if(index===2)this.option=6;
    else if(index===1)this.option=5;
    this.effects.push({tick:this.tick+1,stage:'brake',x,q,index,gate:Number(index!==0),
      u:zeros(),option:this.option,visible:true});
  }

  brake(v,rot){
    // Keep the hard guard and manual stops. Once latched, an optical veto
    // can change the braking profile but cannot restart motion.
    if(this.reason!=='forecast'||!this.extra.stopping)return super.brake(v,rot);
    if(!this.braking)this.stopSpeed=Math.max(0,v);
    this.braking++;
    this.veto=true;
    this.stage='brake';
    const after=!!this.events.length;
    const z=[1,Number(after),clip(v*.5),clip(-rot[6]*8),clip(this.pitchRate*.62),
      clip((this.stopSpeed-v)*4),clip((this.riskDistance-2)*1.4),clip(this.riskRate*2)];
    const [m,n]=approach(this.extra.stopping,z).map(Math.tanh);
    const decel=after ? .080+.026*m : .158+.052*m;
    this.stopSpeed=Math.max(0,Math.min(this.stopSpeed,v+.09)-decel);
    const u=Math.max(0,13.79*this.stopSpeed+clip(5*(this.stopSpeed-v),1.5));
    const fade=Math.max(0,Math.min(1,(40-this.braking)/12));
    const lean=clip(rot[6]+fade*(.052*n-(after ? .085 : 0)*this.pitchRate),after ? .17 : .14);
    this.stopTrace.push([this.tick,decel,lean,u]);
    this.rates=[u,u];
    return {delta:[0,0,u,0,0,u],legs:Array(4).fill([0,lean,0]).flat(),steer:0};
  }

  sense(view,pos,yaw,up){
    if(this.start!==null&&this.phase>=26&&view&&view.distance>1.22&&view.distance<2.8&&
       view.landing==='clear'&&view.height>=.025&&view.height<=.135&&view.depth<=.19&&
       up>=.997&&Math.abs(yaw)<=.045){
      const x=pos+Math.cos(yaw)*view.distance;
      if(this.fresh.length){
        const [k,y]=this.fresh.at(-1),dt=(this.tick-k)*.02;
        let speed=0;
        if(this.fresh.length>=2){
          const [m,p]=this.fresh.at(-2);
          speed=clip((y-p)/(.02*(k-m)),.85);
        }
        if(dt>.18||Math.abs(x-y-speed*dt)>.04)this.fresh=[];
      }
      this.fresh.push([this.tick,x,view.height,view.depth]);
      if(this.fresh.length>4)this.fresh.shift();
    }
    if(this.start===null&&this.fresh.length){
      if(this.fresh.length>this.preview.length&&this.tick-this.fresh.at(-1)[0]<=6)this.preview=this.fresh;
      this.fresh=[];
    }
  }

  features(pos,v,stage){
    const now=this.history.at(-1),b=this.bank;
    let optical=zeros();
    if(b.length){
      const [k,p,h,d,clear]=b.at(-1),age=(this.tick-k)*.02;
      const dv=clip((p-b[0][1])/(.02*Math.max(1,k-b[0][0])));
      optical=[1,Math.min(1,age*7),clip((p-pos-2)*.8),dv,clip((h-.1)*21),
        clip((d-.11)*12),Number(clear),b.length/12];
    }
    const p=this.events.at(-1)?.decision;
    const gaps=p?p.pred[p.index].slice(0,4):[.06,.06,.08,.08];
    return [1,...['load','flight','recover','approach'].map(s=>Number(stage===s)),
      (this.net.goal-2.1)*4,(this.net.goal-v)*7,now[1]*7,now[4]*.36,now[2]*22,now[5]*2,
      now[0]*10,now[3]*.47,now[7]*6,this.y*8,
      this.velocity*2,this.acc*.61,this.shift*8,this.relief,
      ...gaps.map(g=>(g-.047)*20),...optical,
      Math.max(0,this.phase)/36,this.memory[2],this.memory[3],(now[10]-now[18])*4,
      this.previousGate].map(t=>clip(t,1.5));
  }

  correct(pos,v,stage){
    const x=this.features(pos,v,stage);
    const [next,y]=step(this.modelP,x,this.latent);
    this.latent=next;
    const switched=(stage==='recover'||stage==='approach')&&!!x[23];
    if(this.interval===null||(this.interval==='first'&&switched)){
      this.interval=switched?'next':'first';
      this.anchor=this.tick;
      const context=x.concat(next);
      this.advantage=this.extra.critic?critic(this.extra.critic,context):null;
      this.decisionLog.push({tick:this.tick,kind:this.interval,x:context,adv:this.advantage});
    }
    const margin=y[0]-this.extra.threshold;
    let gate=clip(Math.max(0,margin)*2);
    if(this.advantage!==null)gate*=clip(Math.max(0,(this.advantage-this.extra.cut)*8));
    this.previousGate=gate;
    const a=y.slice(1).map(Math.tanh),f=this.phase;
    // Preload in ticks, front/rear hip and knee in rad, wheel and yaw in rad/s.
    const u=zeros();
    if(stage==='load')u[0]=1.72*a[0];
    const air=Math.max(0,Math.min(1,(f-19)/4,(36-f)/3));
    if(f>=19&&air){
      for(let j=1;j<5;j++)u[j]=air*a[j]*[.06,.08,.15,.21][j-1];
      if(f<30)for(const j of [5,6])u[j]=air*a[j]*17;
    }
    if(f>=29){
      const pitch=Math.min(1,(f-29)/5)*a[7];
      u[1]-=.105*pitch;
      u[2]-=.105*pitch;
      u[3]+=.18*pitch;
      u[4]-=.18*pitch;
      for(const j of [5,6])u[j]+=3.6*pitch;
    }
    if(f>=36||f<0){
      for(const j of [5,6])u[j]+=a[8]*2.2;
      u[7]=a[9]*1.4;
    }
    this.motor=u.map(v=>v*gate);
    this.effects.push({tick:this.tick,stage,x,gate,margin,u:this.motor.slice(),visible:!!x[23],
      adv:this.advantage,anchor:this.anchor});
  }

  observe(view,pos,v,yaw,up){
    this.motor=zeros();
    this.sense(view,pos,yaw,up);
    super.observe(view,pos,v,yaw,up);
    if(this.reason)return;
    const f=this.phase;
    if(this.start===null){
      if(this.events.length&&this.bank.length)this.correct(pos,v,'approach');
    }else if(this.tick===this.start){
      this.previousGate=0;
      this.interval=null;
      this.brakeChoice=0;
    }else if(this.tick-this.start>=8){
      if(f<13){
        this.correct(pos,v,'load');
        this.preload+=this.motor[0]/.22;
      }else if(f>=19)this.correct(pos,v,f<31?'flight':'recover');
    }
  }

  update(...inputs){
    const cmd=super.update(...inputs);
    if(this.veto)return cmd;
    const u=this.motor;
    for(let leg=0;leg<4;leg++){
      const axle=leg<2?0:1;
      cmd.legs[3*leg+1]+=u[1+axle];
      cmd.legs[3*leg+2]+=u[3+axle];
    }
    cmd.delta[2]+=u[5];
    cmd.delta[5]+=u[6];
    cmd.steer=clip(cmd.steer+u[7],4);
    this.rates=[cmd.delta[2],cmd.delta[5]];
    return cmd;
  }
}
