// No phase, elapsed time or reference posture in the action network.
import {Kite} from './kite_policy.js?v=ff81ad46d6cf';
import {Vault} from './vault_policy.js?v=ff81ad46d6cf';
import {Keel,fit} from './keel_policy.js?v=ff81ad46d6cf';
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

function median(x){
  x.sort((a,b)=>a-b);
  return (x[Math.floor(x.length/2)]+x[Math.floor((x.length-1)/2)])/2;
}


export class Nova extends Kite {
  constructor(net){
    super(net);
    this.routeH=Array(24).fill(0);
    this.last=Array(6).fill(0);
  }
  motion(dt){return this.track.length?super.motion(dt):this.position}
  packet(pos,v,r,g,q,dq){
    const x=sensed(this,pos,v,r,g,q,dq);
    if(!this.track.length)x.fill(0,6,12);
    const b=this.beams.at(-1),p=this.preview.at(-1);
    x.push(+(this.start!==null),+!!this.track.length,+this.verified,this.seen.length*.2,
      this.preview.length*.25,p?p[1]-pos-2:0,b?b[1]-pos-2:0,b?(b[2]-.1)*16:0,
      b?(b[3]-.14)*10:0,b?(this.tick-b[0])*.1:1.6,this.signal*.2,this.brakeBias,
      this.reduce,r[3]*18,g[2],this.memory[2],...this.last);
    return x.map(a=>clip(a,1.6));
  }
  decide(x,v,yaw,up){
    const {nova:{encoder:[wi,wh,bi,bh],boundary,terminal,theta},motor:w,flow:g,goal}=this.net;
    const a=mul(wi,x,bi),d=mul(wh,this.routeH,bh);
    const h=this.routeH=this.routeH.map((v,j)=>{
      const n=Math.tanh(a[48+j]+sigmoid(a[j]+d[j])*d[48+j]);
      return n+sigmoid(a[24+j]+d[24+j])*(v-n);
    });
    const z=[1,...x.slice(0,4),...x.slice(6,10),x[11],x[26],x[32],...h.slice(0,4)];
    const [lead,bias,hazard,force,slow]=[0,16,32,48,64].map(i=>dot(theta,z,i));
    this.release=dot(terminal[0],h)+terminal[1]+bias;
    this.brakeBias=clip(this.brakeBias+force);
    this.intent=this.start===null?'observe':'motor';
    this.margin=null;
    if(this.start!==null||this.reason)return;
    const pos=this.position,b=this.beams;
    if(b.length>=2){
      const [k,d]=b.at(-1),[t,c]=b[0];
      if(d-pos+.02*(this.tick-k)*clip((d-c)/(.02*Math.max(1,k-t)),.85)<=2.8){
        this.reduce=Math.max(0,Math.min(1,this.reduce+slow));
        if(this.signal+hazard>0){this.reason='forecast';return}
      }
    }
    if(this.seen.length<5)return;
    const dx=this.motion(0)-pos,j=v-2.1;
    const horizon=.57+.045*w[0]+.05*w[1]*j+.018*w[2]*this.relief+Vault.prototype.horizonAdjust.call(this,pos,v);
    const limit=Math.max(1.08,v*horizon+.008*g[2])-.047;
    const target=dot(boundary,[1,j,j*j,v*x[6],x[7],x[8],x[11],x[37],x[0]])+lead;
    this.margin=dx-target;
    if(dx<limit)this.reason='late';
    else if(dx>target)return;
    else if(!this.verified)this.reason='unverified';
    else if(Math.abs(v-goal)>.105)this.reason='speed';
    else if(up<.997)this.reason='tilt';
    else if(Math.abs(yaw)>.045)this.reason='heading';
    else{
      this.intent='launch';
      this.start=this.tick;
      this.phase=this.shift=this.updates=0;
      this.origin=pos;
      this.actions.push('jump');
      this.h.fill(0);this.beams=[];
      this.events.push({tick:this.tick,target,limit,lead});
    }
  }
  motor(x){
    const {body:[wi,wh,bi,bh,w,b,wo,bo],adjust}=this.net.kite;
    const a=mul(wi,x,bi),d=mul(wh,this.h,bh);
    this.h=this.h.map((v,j)=>{
      const n=Math.tanh(a[128+j]+sigmoid(a[j]+d[j])*d[128+j]);
      return n+sigmoid(a[64+j]+d[64+j])*(v-n);
    });
    const z=mul(w,[...this.h,...x],b).map(Math.tanh),out=mul(wo,z,bo);

    if(this.release>0){
      Object.assign(this.events.at(-1),{duration:this.tick-this.start,updates:this.updates});
      this.intent='release';this.reset();return null;
    }
    const u=adjust.map((w,i)=>out[i]+dot(w,z)+w[64]);
    const [A,B,C,D,E,F]=u.map(v=>clip(v)),p=Math.min(0,F),q=Math.min(0,x[21]);
    const fb=[1,A,B,C,D,E,F,p,q,p*x[0],q*x[0],Math.min(0,E),Math.max(0,B),
      Math.min(0,B),x[2],x[3],x[9],x[7],this.routeH[2],this.routeH[3]];
    return u.map((n,j)=>{
      const scale=[.22,.36,10][j%3],off=j%3===2?13.79*this.net.goal+.4:0;
      const bound=[.25,.4,34][j%3];
      return Math.max((-bound-off)/scale,Math.min((bound-off)/scale,n+dot(this.net.nova.theta,fb,80+20*j)));
    });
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
    this.guard(view,pos,v,yaw);
    if(this.reason)return;
    if(view&&view.distance>(active?.65:.96)&&view.distance<(active?1.7:2.8)){
      const x=view.distance*Math.cos(yaw)+pos;
      if(view.landing!=='clear'||view.height<.025||view.height>.135||view.depth>.19){
        if(!active&&view.distance<1.7)this.reason='landing';
      }else if(this.track.length&&Math.abs(this.motion(0)-x)>.04){
        if(!active)this.reason='inconsistent';
      }else{
        this.track.push([this.tick,x]);
        if(this.track.length>10)this.track.shift();
        [this.centre,this.velocity,this.acc]=fit(this.track);
        if(active)this.updates++;
        else{
          this.seen.push([view.height,view.depth]);
          if(this.seen.length>5)this.seen.shift();
          if(this.seen.length>=3){
            const [h,d]=[0,1].map(i=>median(this.seen.map(z=>z[i])));
            this.relief=clip((h-.095)*20+(d-.05)*4);
            if(view.distance<=1.62&&Math.abs(h-view.height)<.015&&Math.abs(d-view.depth)<.035)this.verified=true;
          }
        }
      }
    }
    if(!active&&view&&view.distance>1&&view.distance<3.55&&view.height>=.025&&view.height<=.135){
      const x=view.front*Math.cos(yaw)+pos;
      if(this.early.length&&(this.tick-this.early.at(-1)[0]>9||Math.abs(x-this.early.at(-1)[1])>.17))this.early=[];
      this.early.push([this.tick,x]);
      if(this.early.length>4)this.early.shift();
    }
  }
  update(view,pos,v,r,gyro,q,rate,y,vy){
    const {motor:w,balance,fk,goal,flow:g}=this.net;
    this.tick++;
    const yaw=Math.atan2(r[3],r[0]),roll=Math.atan2(r[7],r[8]),pitch=Math.asin(clip(-r[6]));
    this.memory=[yaw*24,gyro[2]*3,pitch*12,gyro[1]*.4].map((x,j)=>{
      const decay=.76+.14*Math.tanh(g[25+j]);
      return decay*this.memory[j]+(1-decay)*clip(x,1.5);
    });

    this.position=pos;
    if(!this.reason){
      this.signal=0;
      this.optics(view,pos,yaw,v,r,gyro);
      if(this.reason==='forecast')this.reason=null;
      this.observe(view,pos,v,yaw,r[8]);
    }
    const x=this.packet(pos,v,r,gyro,q,rate);
    this.decide(x,v,yaw,r[8]);
    if(this.reason){this.intent='brake';return this.brake(v,r,gyro)}
    const u=this.start===null?null:this.motor(x.slice(0,22));
    this.last=u?u.slice():Array(6).fill(0);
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
    legs=legs.map((v,i)=>clip(v,i%3===2?.4:.25));
    return {legs,delta,steer};
  }
}
