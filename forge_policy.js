// D1 sensor bus only. The frozen embedding feeds one direct motor head.
import {Nova} from './nova_policy.js?v=03d0d88caf6f';
const dot=(a,b,i=0)=>b.reduce((s,x,k)=>s+a[k+i]*x,0);
const clip=(x,b=1)=>Math.min(b,Math.max(-b,x));
const mul=(m,v,b)=>m.map((w,i)=>dot(w,v)+b[i]);
const sigmoid=x=>1/(1+Math.exp(-clip(x,60)));
export class Forge extends Nova {
  constructor(net){
    super(net);
    this.response=Array(4).fill(0);
    this.drive=0;
  }
  decide(x,v,yaw,up){
    const {forge:{weights:w,refine:r,response,reach},nova:{boundary}}=this.net;
    if(this.start!==null){
      this.response=[x[1],x[2],Math.abs(x[3]),.5*(x[16]+x[21])].map((f,i)=>.94*this.response[i]+.06*f);
    }
    const z=this.response,seen=!!this.events.length;
    const move=[1,x[0],x[1],x[6],x[7],x[8],x[11],z[0],z[1]];
    const vector=[1,...x.slice(0,6),...x.slice(12,22),x[34],...z,+seen,x[0]*x[1],x[1]*x[1]];
    const forecast=[...response.map(row=>dot(row,[...vector,this.drive])),(dot(reach,vector)-.65)*3].map(n=>clip(n,1.6));
    const post=[1,x[0],x[1],...forecast,z[0],z[1]];
    this.anticipate=x[31]<1.6||seen;
    this.forgeLead=clip(clip(dot(w,move,108),.055)+dot(r,post,93),.055);
    const entry=boundary[0];
    boundary[0]+=this.forgeLead;
    try{super.decide(x,v,yaw,up)}finally{boundary[0]=entry}
    this.release+=dot(w,[1,...x.slice(1,4)],126);
    this.drive=0;
    if(this.events.length||this.anticipate){
      const f=[1,...x.slice(0,4),x[16]+x[21],...z.slice(0,3)];
      const trim=this.events.length?clip(dot(w,f,117),1.8):0;
      this.drive=clip(trim+dot(r,post,84),1.8);
    }
  }
  motor(x){
    const {body:[wi,wh,bi,bh,w,b]}=this.net.kite;
    const a=mul(wi,x,bi),d=mul(wh,this.h,bh);
    this.h=this.h.map((v,j)=>{
      const n=Math.tanh(a[128+j]+sigmoid(a[j]+d[j])*d[128+j]);
      return n+sigmoid(a[64+j]+d[64+j])*(v-n);
    });
    if(this.release>0){
      Object.assign(this.events.at(-1),{duration:this.tick-this.start,updates:this.updates});
      this.intent='release';this.reset();return null;
    }
    const {centers,width,latent,refine:r}=this.net.forge;
    const dist=centers.map((c,j)=>-3*c.reduce((s,v,i)=>s+(v-this.h[i])**2,0)/width[j]);
    const mx=Math.max(...dist),prob=dist.map(n=>Math.exp(n-mx)),total=prob.reduce((a,b)=>a+b,0);
    const p=prob.map(n=>n/total),z=mul(w,[...this.h,...x],b).map(Math.tanh);
    const features=[...this.h,...z,...x,...p,...this.routeH.slice(0,4),...this.response,1];
    const gain=x[0]+Math.tanh(dot(r,[x[0],this.response[0],this.response[1]],102));
    const u=latent.map((row,j)=>{
      return dot(row,features)+gain*p.reduce((s,v,i)=>s+v*r[6*i+j],0);
    });
    const wheel=.5*(u[2]+u[5]);
    const inp=[1,x[0],x[1],x[2],x[3],.5*(x[13]+x[18]),.5*(x[15]+x[20]),
      .5*(x[16]+x[21]),x[16]-x[21],wheel,Math.min(0,wheel)*x[0],this.response[0]];
    const [common,diff]=this.net.forge.power.map(w=>Math.tanh(dot(w,inp)));
    u[2]+=.78*common+.25*diff;
    u[5]+=.78*common-.25*diff;
    return u.map((n,j)=>{
      const scale=[.22,.36,10][j%3],off=j%3===2?13.79*this.net.goal+.4:0;
      const limit=[.25,.4,34][j%3];
      return Math.max((-limit-off)/scale,Math.min((limit-off)/scale,n));
    });
  }
  update(...args){
    const cmd=super.update(...args);
    if(this.stage==='cruise'&&!this.reason&&(this.events.length||this.anticipate)){
      for(const i of [2,5])cmd.delta[i]=clip(cmd.delta[i]+this.drive,34);
      this.rates=[cmd.delta[2],cmd.delta[5]];
    }
    return cmd;
  }
}
