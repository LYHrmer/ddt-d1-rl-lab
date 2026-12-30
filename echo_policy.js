// Same 44 fields and one 16-dimensional GRU as the detached Python actor.
import {Nova} from './nova_policy.js?v=9de1faf8e293';
const mul=(m,x,b)=>m.map((r,i)=>r.reduce((s,v,j)=>s+v*x[j],0)+b[i]);
const sigmoid=x=>1/(1+Math.exp(-Math.max(-60,Math.min(60,x))));
export class Echo extends Nova {
  constructor(net){
    super(net);
    this.core=Array(16).fill(0);
  }
  decide(x,v,yaw,up){
    const {echo:[wi,wh,bi,bh,m,b,y,c],nova:{boundary,terminal}}=this.net;
    const a=mul(wi,x,bi),d=mul(wh,this.core,bh);
    this.core=this.core.map((prev,i)=>{
      const n=Math.tanh(a[32+i]+sigmoid(a[i]+d[i])*d[32+i]);
      return n+sigmoid(a[16+i]+d[16+i])*(prev-n);
    });
    this.residual=mul(y,mul(m,[...x,...this.core],b).map(Math.tanh),c).map(Math.tanh);
    const entry=boundary[0],release=terminal[1];
    this.echoLead=.027*this.residual[0];
    boundary[0]+=this.echoLead;
    terminal[1]+=1.7*this.residual[1];
    try{super.decide(x,v,yaw,up)}
    finally{boundary[0]=entry;terminal[1]=release}
  }
  motor(x){
    const prior=super.motor(x);
    if(prior===null)return null;
    return prior.map((p,j)=>{
      const u=p+[.055,.074,.18,.20,.115,.18][j]*this.residual[j+2]+.32*this.residual[8]*(this.last[j]-p);
      const scale=[.22,.36,10][j%3],off=j%3===2?13.79*this.net.goal+.4:0;
      const bound=[.25,.4,34][j%3];
      return Math.max((-bound-off)/scale,Math.min((bound-off)/scale,u));
    });
  }
}
