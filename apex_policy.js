// Deployment mirror. Includes no physics bindings or environment description.
import {Kite} from './kite_policy.js?v=03d0d88caf6f';
const clip=(x,b=1)=>Math.min(b,Math.max(-b,x));
const dense=(m,b,x)=>m.map((w,i)=>w.reduce((s,v,j)=>s+v*x[j],0)+b[i]);
const median=values=>{
  values.sort((a,b)=>a-b);
  const k=Math.floor(values.length/2);
  return values.length%2?values[k]:(values[k-1]+values[k])*.5;
};
function context(a,x){
  const [t,end]=a.track.at(-1);
  const slopes=[3,6,10].map(n=>{
    const [k,old]=a.track.slice(-n)[0];
    return clip((end-old)/(.02*Math.max(1,t-k)),.85);
  });
  const [h,d]=[0,1].map(j=>median(a.seen.map(v=>v[j])));
  const goal=a.net.goal,v=goal-x[1]/5,ttc=x[9]/Math.max(1,v);
  return [goal,v,h,d,x[2],x[3],x[13],x[17],a.velocity,a.acc,...slopes,
    a.motion(ttc)-a.position-x[9],a.motion(ttc+.16)-a.position-x[9],
    x[9]-goal*.6,a.initial[0]-goal*.6,a.initial[1],a.initial[2]];
}
function choose({center,scale,actions,heads,blend:[beta,temp]},f){
  const z=f.map((v,i)=>clip((v-center[i])*scale[i],3));
  const result=Array(49).fill(0);
  for(const [w,b,u,c,v,d] of heads){
    const prediction=dense(v,d,dense(u,c,dense(w,b,z).map(Math.tanh)).map(Math.tanh));
    prediction.forEach((y,i)=>result[i]+=y);
  }
  const scores=actions.map((_,j)=>{
    const [q,front,rear,fast,margin,energy]=result.slice(j*7,j*7+6).map(x=>x/heads.length);
    return q+beta*(Math.min(front,rear)+.45*margin+.28*fast-.10*energy);
  });
  const top=Math.max(...scores);
  if(!temp)return actions[scores.indexOf(top)].slice();
  const p=scores.map(y=>Math.exp((y-top)/temp)),sum=p.reduce((a,b)=>a+b);
  return actions[0].map((_,j)=>p.reduce((n,t,i)=>n+t*actions[i][j],0)/sum);
}
export class Apex extends Kite {
  observe(view,pos,...args){
    this.position=pos;
    super.observe(view,pos,...args);
  }
  motor(x){
    if(this.start===this.tick)this.last=null;
    const u=this.raw(x);
    if(this.net.apex.smooth&&u&&this.last)for(let i=0;i<u.length;i++)u[i]+=.16*(this.last[i]-u[i]);
    this.last=u;
    return u;
  }
  raw(x){
    if(this.start===this.tick){
      this.option=null;
      this.initial=[x[9],this.velocity,this.acc];
    }
    if(!this.option&&(this.updates>=2||x[13]<-.45))this.option=choose(this.net.apex,context(this,x));
    if(!this.option)return super.motor(x);
    const [offset,sweep,flex,drive]=this.option;
    const y=x.slice();
    y[9]+=offset;y[10]+=1.5*offset;y[11]=clip(y[11]+5*offset);
    const u=super.motor(y);
    if(!u)return u;
    const load=Math.min(1,Math.max(0,-u[1])*Math.min(1,Math.max(0,1+u[5])));
    const gate=Math.min(1,Math.max(0,-.48*u[5]-.45*x[21]));
    u[3]+=sweep*gate;u[4]+=flex*gate;u[2]+=drive*load;u[5]+=drive*load;
    return u;
  }
}
