// The controller receives the very same depth/IMU/encoder packet on every lane.
import {Cedar} from './cedar_policy.js?v=9de1faf8e293';
import {Span} from './span_policy.js?v=9de1faf8e293';
import {step} from './cedar_value.js?v=9de1faf8e293';
const dot=(a,b)=>a.reduce((t,v,i)=>t+v*b[i],0);
const clip=(v,b)=>Math.max(-b,Math.min(b,v));
function predict([scale,mean,w,b,out,c],x){
  const z=x.map((v,i)=>clip((v-mean[i])*scale[i],4));
  return dot(out,w.map((row,j)=>Math.tanh(dot(row,z)+b[j])))+c;
}

export class Vista extends Cedar {
  constructor(weights){
    const net=structuredClone(weights);
    super(net);
    // Reuse Cedar's encoder projection, with the global gate replaced by
    // independent channels. Output zero now controls cadence, not a gate.
    this.cadenceRow=this.modelC[2][0].slice();
    this.modelC[2][0].fill(0);
    this.modelC[2][0][0]=.5;
    this.modelC[2][12].fill(0);
    this.beams=[];
  }

  inputsC(...args){
    const x=super.inputsC(...args),f=this.features;
    x.fill(0,29,34);x[35]=0;
    if(f){
      x.splice(29,5,f[12]-1,4*f[13],f[15],f[16],f[18]);
      x[35]=f[8];
    }
    const z=x.map(a=>clip(a,1.5));
    // Read-only prediction. Cedar advances this state once in update.
    const [state,action]=step(this.modelC,z,this.latent);
    this.cadence=dot(this.cadenceRow,[...z,...state]);
    this.launch=.54*Math.tanh(action[1]);
    return z;
  }

  advancePhase(...args){
    const f=this.phase,done=super.advancePhase(...args);
    if(f>=19&&!done){
      this.factor=Math.exp(.50*Math.tanh(this.cadence));
      this.phase=f+this.factor*(this.phase-f);
    }
    return done;
  }

  optics(view,pos,yaw){
    const z=super.optics(view,pos,yaw),k=this.tick+1,f=this.phase;
    let b=this.beams;
    if(b.length&&k-b.at(-1)[0]>12)b=[];
    if(view&&(f<0||f>=21)&&view.distance>.95&&view.distance<3.62){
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
    this.beams=b;
    this.features=null;
    this.signal=this.jumpQ=null;
    if(!b.length||this.reason)return z;
    const [t,x,h,d,clear,w,y,c,l,r]=b.at(-1),age=.02*(k-t);
    const dv=clip((x-b[0][1])/(.02*Math.max(1,t-b[0][0])),.85);
    const front=x-pos+age*dv,[v,pitch,rate]=this.packet,after=Number(!!this.events.length);
    const stop=dot(this.net.vista.reach,[1,v,v*v,after,v*after,pitch,rate]);
    const margin=front-.46-stop-.12*v+Math.min(0,dv)*.6;
    const recent=b.slice(-4),mean=j=>recent.reduce((n,a)=>n+a[j],0)/recent.length;
    this.features=[v,this.net.goal,after,pitch,rate,yaw,h,d,clear,mean(2),mean(3),dv,w,y,c,l,r,
      mean(5),margin,stop,front,0,0,0,0,0,age,b.length];
    if(b.length>=2&&(this.start===null||f>=41)&&front<=2.8){
      this.signal=predict(this.net.vista.heads.stop,this.features);
      if(this.signal>0)this.reason='forecast';
    }
    return z;
  }

  horizonAdjust(pos,v){
    const adj=Span.prototype.horizonAdjust.call(this,pos,v);
    if(!this.features||!this.verified||this.reason)return adj;
    const {motor:w,flow:g,goal}=this.net;
    const ref=.57+.045*w[0]+.05*w[1]*(v-2.1)+.018*w[2]*this.relief+adj;
    const dx=this.motion(0)-pos,trigger=Math.max(1.08,v*ref+.008*g[2]);
    const spare=dx-trigger,future=this.motion(.02)-pos-.02*v-trigger;
    if(spare>0&&future>=-.045&&Math.abs(v-goal)<=.105&&
       this.packet[3]>=.997&&Math.abs(this.features[5])<=.045){
      this.jumpQ=this.launch-spare;
      if(this.jumpQ>0){
        this.advanceM=spare;
        return adj+(dx+.00001-.008*g[2])/v-ref;
      }
    }
    return adj;
  }

  update(view,pos,v,rot,gyro,q,rate,y,vy){
    this.packet=[v,-rot[6],gyro[1],rot[8]];
    this.advanceM=0;this.factor=null;
    const cmd=super.update(view,pos,v,rot,gyro,q,rate,y,vy);
    if(this.start===this.tick)this.beams=[];
    const e=this.effects.at(-1),x=this.features;
    e.q[1]=this.signal??0;
    e.lead=this.advanceM/Math.max(.1,v);
    e.spatial=x?[x[12],x[13],x[14],x[18],x[19],x[15],x[16]]:null;
    e.cadence=this.factor;e.launch=this.launch;
    e.stopQ=this.signal;e.jumpQ=this.jumpQ;
    return cmd;
  }
}
