// No phase, elapsed time or reference posture in the action network.
import {Vault} from './vault_policy.js?v=03d0d88caf6f';
import {Keel,fit} from './keel_policy.js?v=03d0d88caf6f';
const dot=(a,b,i=0)=>b.reduce((s,x,k)=>s+a[k+i]*x,0);
const clip=(x,b=1)=>Math.min(b,Math.max(-b,x));
const mul=(m,v,b)=>m.map((w,i)=>dot(w,v)+b[i]);
const sigmoid=x=>1/(1+Math.exp(-clip(x,60)));
function risk([scale,mean,w,b,out,c],x){
  const z=x.map((v,i)=>clip((v-mean[i])*scale[i],4));
  return dot(out,mul(w,z,b).map(Math.tanh))+c;
}
function sensed(a,pos,v,r,g,q,dq){
  const {goal}=a.net;
  const x=[(goal-2.1)*4,(goal-v)*5,-r[6]*9,g[1]*.38,r[7]*10,g[0]*.38,
    a.relief,a.velocity*2,a.acc*.45,a.motion(0)-pos,(a.motion(.42)-pos-goal*.42)*1.5,
    clip((a.motion(.56)-pos-.6*goal)*5)];
  for(const i of [0,8])x.push(((q[i+1]+q[i+5])*.5-.8)*4,((q[i+2]+q[i+6])*.5+1.5)*2.6,
    (dq[i+1]+dq[i+5])*.045,(dq[i+2]+dq[i+6])*.027,((dq[i+3]+dq[i+7])*.5-goal*13.79)*.085);
  return x.map(a=>clip(a,1.6));
}

export class Kite extends Vault {
  constructor(net){
    super(net);
    this.h=Array(64).fill(0);
    this.events=[];this.effects=[];this.beams=[];this.stopTrace=[];
    this.relief=this.signal=this.reduce=this.brakeBias=0;
  }
  motor(x){
    const {body:[wi,wh,bi,bh,w,b,wo,bo],adjust}=this.net.kite;
    const a=mul(wi,x,bi),d=mul(wh,this.h,bh);
    this.h=this.h.map((v,j)=>{
      const n=Math.tanh(a[128+j]+sigmoid(a[j]+d[j])*d[128+j]);
      return n+sigmoid(a[64+j]+d[64+j])*(v-n);
    });
    const z=mul(w,[...this.h,...x],b).map(Math.tanh),out=mul(wo,z,bo);
    if(out[6]>0){
      Object.assign(this.events.at(-1),{duration:this.tick-this.start,updates:this.updates});
      this.reset();
      return null;
    }
    return adjust.map((w,i)=>out[i]+dot(w,z)+w[64]);
  }
  optics(view,pos,yaw,v,r,g){
    const k=this.tick;
    let b=this.beams;
    if(b.length&&k-b.at(-1)[0]>12)b=[];
    if(view&&view.distance>.95&&view.distance<3.62){
      const x=pos+view.front*Math.cos(yaw);
      if(b.length&&Math.abs(b.at(-1)[1]-x)>.18)b=[];
      const {width:w,lateral:y}=view;
      function overlap(c){
        c-=view.front*Math.tan(yaw);
        return Math.max(0,Math.min(y+w/2,c+.065)-Math.max(y-w/2,c-.065))/.13;
      }
      b.push([k,x,view.height,view.depth,Number(view.landing==='clear'),w,y,
              Number(view.clipped),overlap(.2),overlap(-.2)]);
      if(b.length>12)b.shift();
    }
    this.beams=b;this.reduce=0;
    if(b.length<2)return;
    const [t,x,h,d,clear,w,y,c,l,right]=b.at(-1),age=.02*(k-t);
    const dv=clip((x-b[0][1])/(.02*Math.max(1,t-b[0][0])),.85);
    const front=x-pos+age*dv;
    if(front>2.8)return;
    const pitch=-r[6],rate=g[1],after=Number(!!this.events.length);
    const stop=dot(this.net.kite.reach,[1,v,v*v,after,v*after,pitch,rate]);
    const margin=front-.46-stop-.12*v+Math.min(0,dv)*.6;
    const recent=b.slice(-4),mean=j=>recent.reduce((n,a)=>n+a[j],0)/recent.length;
    const f=[v,this.net.goal,after,pitch,rate,yaw,h,d,clear,mean(2),mean(3),dv,w,y,c,l,right,
      mean(5),margin,stop,front,0,0,0,0,0,age,b.length];
    const z=[1,after,pitch*16,rate*.6,(v-2.1)*5,(h-.12)*25,(d-.14)*12,dv*2,margin,w-1].map(x=>clip(x,1.5));
    const u=this.net.kite.route.slice(1).map(w=>Math.tanh(dot(w,z)));
    this.signal=risk(this.net.kite.stop,f)+.12*u[0];
    this.brakeBias=u[1];
    if(this.start===null){
      this.reduce=Math.max(0,u[2]);
      if(this.signal>0)this.reason='forecast';
    }
  }
  brake(v,r,g){
    if(this.reason!=='forecast')return super.brake(v,r);
    if(!this.braking)this.stopSpeed=Math.max(0,v);
    this.braking++;this.veto=true;this.stage='brake';
    const after=this.events.length>0,decel=(after?.065:.20)*(1+.16*this.brakeBias);
    this.stopSpeed=Math.max(0,Math.min(this.stopSpeed,v+.09)-decel);
    const u=Math.max(0,13.79*this.stopSpeed+clip(5*(this.stopSpeed-v),1.5));
    const fade=Math.max(0,Math.min(1,(35-this.braking)/12));
    const lean=clip(r[6]-fade*(after?.085:0)*g[1],after?.17:.14);
    this.stopTrace.push([this.tick,decel,lean,u]);
    this.rates=[u,u];
    return {delta:[0,0,u,0,0,u],legs:Array(4).fill([0,lean,0]).flat(),steer:0};
  }
  horizonAdjust(pos,v){
    const {motor:w,flow:g,goal}=this.net;
    let adj=super.horizonAdjust(pos,v);
    const ref=.57+.045*w[0]+.05*w[1]*(v-2.1)+.018*w[2]*this.relief+adj;
    const dx=this.motion(0)-pos,trigger=Math.max(1.08,v*ref+.008*g[2]);
    const spare=dx-trigger,future=this.motion(.02)-pos-.02*v-trigger;
    this.leadM=0;
    if(spare>0&&spare<.013&&future<-.030)adj+=(spare+.0001)/Math.max(v,1);
    else if(this.verified&&spare>0&&future>=-.045&&Math.abs(v-goal)<=.105&&this.safe){
      const z=[1,(goal-2.1)*4,this.velocity*2,this.acc*.55,this.relief,clip((this.motion(.56)-pos-.6*goal)*6),
        spare*5,(v-goal)*7,this.memory[2]*5,Number(!!this.events.length)];
      const lead=.54*Math.tanh(dot(this.net.kite.route[0],z));
      if(lead>spare){
        this.leadM=spare;
        adj+=(dx+.00001-.008*g[2])/v-ref;
      }
    }
    return adj;
  }
  observe(view,pos,v,yaw,up){
    this.safe=up>=.997&&Math.abs(yaw)<=.045;
    const active=this.start!==null;
    if(!active){
      if(this.preview.length&&this.tick-this.preview.at(-1)[0]<=6){
        this.track=this.preview.map(([k,x])=>[k,x]);
        this.seen=this.preview.map(([, ,h,d])=>[h,d]);
        [this.centre,this.velocity,this.acc]=fit(this.track);
        this.early=[];
      }
      this.preview=[];
    }else if(view&&view.distance>1.22&&view.distance<2.8&&view.landing==='clear'&&view.height>=.025&&
            view.height<=.135&&view.depth<=.19&&this.safe){
      const x=pos+Math.cos(yaw)*view.distance;
      if(this.preview.length){
        const [k,last]=this.preview.at(-1),dt=(this.tick-k)*.02;
        let speed=0;
        if(this.preview.length>=2){
          const [t,y]=this.preview.at(-2);
          speed=clip((last-y)/(.02*(k-t)),.85);
        }
        if(dt>.18||Math.abs(x-last-speed*dt)>.04)this.preview=[];
      }
      this.preview.push([this.tick,x,view.height,view.depth]);
      if(this.preview.length>4)this.preview.shift();
    }
    Keel.prototype.observe.call(this,view,pos,v,yaw,up);
    if(this.reason)return;
    if(!active&&view&&view.distance>1&&view.distance<3.55&&view.height>=.025&&view.height<=.135){
      const x=view.front*Math.cos(yaw)+pos;
      if(this.early.length&&(this.tick-this.early.at(-1)[0]>9||Math.abs(x-this.early.at(-1)[1])>.17))this.early=[];
      this.early.push([this.tick,x]);
      if(this.early.length>4)this.early.shift();
    }
    if(this.start===this.tick){
      this.h.fill(0);this.beams=[];
      this.events.push({tick:this.tick,lead:this.leadM});
    }
  }
  update(view,pos,v,r,gyro,q,rate,y,vy){
    const {motor:w,balance,fk,goal,flow:g}=this.net;
    this.tick++;
    if(this.reason)return this.brake(v,r,gyro);
    const yaw=Math.atan2(r[3],r[0]),roll=Math.atan2(r[7],r[8]),pitch=Math.asin(clip(-r[6]));
    this.memory=[yaw*24,gyro[2]*3,pitch*12,gyro[1]*.4].map((x,j)=>{
      const decay=.76+.14*Math.tanh(g[25+j]);
      return decay*this.memory[j]+(1-decay)*clip(x,1.5);
    });
    this.optics(view,pos,yaw,v,r,gyro);
    if(!this.reason)this.observe(view,pos,v,yaw,r[8]);
    if(this.reason)return this.brake(v,r,gyro);
    const u=this.start===null?null:this.motor(sensed(this,pos,v,r,gyro,q,rate));
    this.stage=u?'gru':'cruise';
    const rel=fk.map(a=>a[0]+dot(a,q,1)),com=[0,3,6].map(i=>dot(r,rel,i));
    this.com=com;
    const [m0,m1,m2,m3]=this.memory;
    let legs=Array(12).fill(0),delta;
    if(!u){
      const aim=Math.min(goal,this.tick*.060),s=13.79*aim+.4+clip((aim-v)*6,2)-1.35*this.reduce;
      delta=[0,0,s,0,0,s];
    }else{
      delta=u.map((a,j)=>a*[.22,.36,10][j%3]);
      for(const i of [2,5])delta[i]+=13.79*goal+.4;
      this.effects.push([this.tick,this.tick-this.start,...u]);
      const rz=clip(roll*16,1.5),gz=clip(gyro[0]*.4,1.5);
      const hip=w.at(-4)*rz*.028+w.at(-3)*gz*.022,lateral=w.at(-2)*rz*.042+w.at(-1)*gz*.031;
      legs=[0,3].flatMap(j=>[-1,1].flatMap(sign=>[hip,delta[j],delta[j+1]+sign*lateral]));
    }
    const feat=[y*8,vy*7,r[3]*25,gyro[2]*4,r[7]*15,com[1]*20].map(x=>clip(x,1.5));
    let [ds,hip,lean]=[0,6,12].map(i=>Math.tanh(dot(balance,feat,i+(u?18:0))));
    hip+=.4*Math.tanh(g[37]*m0+g[38]*m1+g[39]*feat[4]);
    lean+=.45*Math.tanh(g[40]*m0+g[41]*m1+g[42]*feat[4]);
    for(let k=0;k<4;k++){
      legs[k*3]+=.04*hip;
      legs[k*3+2]+=.045*lean*(k%2?1:-1);
    }
    const corr=Math.tanh((g[43]*.5-.6)*m0+g[44]*.5*m1+g[45]*.6*feat[1]+(g[46]*.6-.48)*feat[2]+g[47]*.4*feat[3]);
    let steer=clip(clip(-12*yaw-1.4*gyro[2],2)+3.4*ds+1.6*corr,4);
    if(g.length===80){
      // Infer asymmetric support using joint and inertial history only.
      this.support=[gyro[0]*1.4,roll*18,(q[2]-q[6])*12,(q[10]-q[14])*12].map((x,j)=>{
        const decay=.66+.25*Math.tanh(g[48+j]);
        return decay*this.support[j]+(1-decay)*clip(x,1.5);
      });
      const state=[...this.support,...feat.slice(1,4)];
      const [dh,dl,dr,turn]=[52,59,66,73].map(i=>Math.tanh(dot(g,state,i)));
      for(let k=0;k<4;k++){
        legs[k*3]+=.038*dh;
        legs[k*3+2]+=.067*(k<2?dl:dr)*(k%2?1:-1);
      }
      steer=clip(steer+2.2*turn,4);
    }
    this.rates=[delta[2],delta[5]];
    return {legs,delta,steer};
  }
}
