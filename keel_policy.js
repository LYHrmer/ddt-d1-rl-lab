// The speed command, optical detections, IMU and encoder estimates are the
// only inputs to the deployed controller. Match keel_policy.py at 50 Hz.
import {Axis} from './axis_policy.js?v=6c6263857a98';

const clip=(x,b=1)=>Math.max(-b,Math.min(b,x));
function median(x){
  x.sort((a,b)=>a-b);
  return (x[Math.floor(x.length/2)]+x[Math.floor((x.length-1)/2)])/2;
}

function fit(track){
  const [t,x]=track.at(-1),n=track.length,w=2.18;
  if(n<3)return [x,0,0];
  let a=0,b=0,aa=0,ab=0,bb=0,u=0,au=0,bu=0;
  for(const [k,y] of track){
    const phi=w*(k-t)*.02,r=Math.sin(phi)/w,s=(1-Math.cos(phi))/(w*w);
    a+=r;b+=s;aa+=r*r;ab+=r*s;bb+=s*s;
    u+=y-x;au+=r*(y-x);bu+=s*(y-x);
  }
  const A=aa-a*a/n+.00028,B=ab-a*b/n,C=bb-b*b/n+.000045;
  const D=au-a*u/n,E=bu-b*u/n;
  const v=clip((D*C-E*B)/(A*C-B*B),.78),acc=clip((A*E-D*B)/(A*C-B*B),1.8);
  return [x+clip((u-v*a-acc*b)/n,.006),v,acc];
}

export class Keel extends Axis {
  constructor(net){
    const k=net.keel;
    if(k.length!==32||!k.every(Number.isFinite))throw Error('Invalid Keel weights');
    const axis=Array(48).fill(0);
    for(let i=0;i<2;i++){
      for(let j=0;j<8;j++)axis[i*24+j]=k[8*i+j];
      for(let j=0;j<3;j++){
        axis[i*24+8+j]=k[16+i*3+j];
        axis[i*24+16+j]=k[22+i*3+j];
      }
    }
    super({...net,axis,flow:Array.from(net.flow)});
    this.preload=net.flow[4];
    this.hazards=[];
    this.bound=this.closing=this.adjust=0;
  }
  motion(dt){
    const t=dt+.02*(this.tick-this.track.at(-1)[0]),w=2.18;
    return this.centre+clip(this.velocity*Math.sin(w*t)/w+this.acc*(1-Math.cos(w*t))/(w*w),.36);
  }
  guard(view,pos,v,yaw){
    if(this.start!==null||!view||view.distance<=.96||view.distance>=2.80)return;
    const front=view.front*Math.cos(yaw);
    if(!(view.height>.135||view.depth>.19)){
      this.hazards=[];
      return;
    }
    const x=front+pos,last=this.hazards.at(-1);
    if(last&&(this.tick-last[0]>12||Math.abs(x-last[1])>.15))this.hazards=[];
    this.hazards.push([this.tick,x]);
    if(this.hazards.length>8)this.hazards.shift();
    if(this.hazards.length<2)return;
    const [k,y]=this.hazards[0];
    this.closing=clip((y-x)/(.02*(this.tick-k)),.85);
    const approach=Math.max(.44,Math.min(.68,.40+.72*Math.max(0,this.closing)));
    this.bound=.46+.12*v+v*v/4.55+approach;
    if(front<=this.bound)this.reason='envelope';
  }
  observe(view,pos,v,yaw,up){
    this.guard(view,pos,v,yaw);
    if(this.reason)return;
    const active=this.start!==null;
    if(active&&this.phase>=15)return;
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
    if(active||this.seen.length<5||this.reason)return;
    const {motor:w,flow:g,goal}=this.net;
    const horizon=.57+.045*w[0]+.05*w[1]*(v-2.1)+.018*w[2]*this.relief+(this.horizonAdjust?.(pos,v)??0);
    const trigger=Math.max(1.08,v*horizon+.008*g[2]),dx=this.motion(0)-pos;
    if(dx<=trigger||this.motion(.02)-pos-.02*v<trigger-.045){
      if(!this.verified)this.reason='unverified';
      else if(dx<trigger-.047)this.reason='late';
      else if(Math.abs(v-goal)>.105)this.reason='speed';
      else if(up<.997)this.reason='tilt';
      else if(Math.abs(yaw)>.045)this.reason='heading';
      else{
        this.start=this.tick;
        this.phase=this.shift=this.updates=0;
        this.origin=pos;
        this.actions.push('jump');
      }
    }
  }
  advancePhase(...args){
    const {keel:k,goal}=this.net;
    this.adjust=Math.tanh(k[28]+k[29]*this.velocity*3+k[30]*this.relief+k[31]*(goal-2.1)*5);
    this.net.flow[4]=this.preload+4.5*this.adjust;
    return super.advancePhase(...args);
  }
}

export {fit};
