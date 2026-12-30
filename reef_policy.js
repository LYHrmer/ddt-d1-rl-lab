// Same discrete action values as reef_policy.py. No world or obstacle handles.
import {infer} from './arc_policy.js?v=0e17ab2a2d74';
import {Sail,sweep} from './sail_policy.js?v=0e17ab2a2d74';

export function walls(points,view){
  const out=[2.71,2.55,2.71,2.55];
  for(let k=0;k<points.length;k+=3){
    const dx=points[k]-view.distance,y=points[k+1]-view.lateral;
    if(points[k+2]>-.095&&dx>-.6&&dx<2.71&&Math.abs(y)>.36&&Math.abs(y)<2.55){
      const j=y>0?0:2;
      out[j]=Math.min(dx,out[j]);out[j+1]=Math.min(Math.abs(y),out[j+1]);
    }
  }
  return out.map(v=>Math.round(v*1000)/1000);
}

const clip=v=>Math.min(2,Math.max(-2,v));
export function select(net,o,s,w){
  if(w[0]>=2.71||w[2]>=2.71)return null;
  const {model,profiles,choice:[risk,weight]}=net;
  let best=-Infinity,action;
  for(let j=0;j<16;j++){
    const side=j>>3,k=j%8,[a,g,v]=profiles[k],half=o[2]/2;
    const gate=Math.max(o[1]/2,s[0]?s[0]+.16:0)+g;
    const head=w[2*side]-gate,residual=w[2*side+1]-half-a;
    const station=(d,r)=>clip(5*(residual-r+Math.max(0,head-d)*.17/v));
    const input=[station(.43,.07),station(.29,.22),station(.16,.255),clip((head-.36)*2),
        residual*2,(a-.415)*10,(g-.535)*6,(v-.13)*7,(half-.67)*3,o[4]*(1-2*side)*10,s[0],o[1]*4,(o[6]-.6)*3];
    const dot=(x,y)=>x.reduce((sum,f,i)=>sum+f*y[i],0);
    let mean=0,cost=0;
    const prob=model.w.map((matrix,i)=>{
      const h=matrix.map((row,t)=>Math.tanh(dot(row,input)+model.b[i][t]));
      const z=model.out[i].map((r,t)=>dot(r,h)+model.bias[i][t]);
      const p=1/(1+Math.exp(-Math.max(-50,Math.min(50,z[0]))));
      mean+=p;cost+=clip(z[1]);
      return p;
    });
    mean/=prob.length;
    const sd=Math.sqrt(prob.reduce((sum,p)=>sum+(p-mean)**2,0)/prob.length);
    const score=mean-risk*sd-weight*cost/prob.length;
    if(score>best){best=score;action={side,k,a,gate,v}}
  }
  return action;
}

export function flex(net,o,s,w,vy,action){
  if(!action||!net)return action;
  const {a,side,gate,v,k}=action;
  const half=o[2]/2,head=w[2*side]-gate,res=w[2*side+1]-half-a;
  const station=(d,r)=>clip(5*(res-r+Math.max(0,head-d)*.17/v));
  const g=(k&2)?.61:.46;
  const x=[station(.43,.07),station(.29,.22),clip((head-.36)*2),(g-.535)*6,(v-.13)*7,
    (half-.67)*3,o[4]*(1-2*side)*10,s[0],o[1]*5,(o[6]-.6)*4,Math.abs(o[4])*12,vy*(1-2*side)*10];
  const q=net.advantage.map(layers=>infer(layers,x));
  const mu=q.reduce((a,b)=>a+b,0)/q.length;
  const sd=Math.sqrt(q.reduce((a,b)=>a+(b-mu)**2,0)/q.length);
  return mu-net.risk*sd>net.hurdle?{...action,a:net.amplitude}:action;
}

export class Reef extends Sail{
  constructor(w,cloud){
    super(w,cloud);
    if(w.reef?.version!=='reef-1'||w.reef.profiles.length!==8)throw Error('Invalid Reef weights');
    this.reef=w.reef;
    this.flex=w.reefFlex;
  }
  request(c,x,y,r,sim,s){
    const n=this.events.length,skill=super.request(c,x,y,r,sim,s);
    if(this.events.length>n&&skill==='detour'&&this.bypass){
      const p=this.cloud(sim),e=this.events.at(-1);
      const scan=sweep(p,c.view),flanks=walls(p,c.view);
      const a=flex(this.flex,e.obs,scan,flanks,sim.ay,select(this.reef,e.obs,scan,flanks));
      if(a){
        e.action=a.side?'right':'left';
        e.profile=a;
        this.profile=a;
        const b=this.bypass;
        b.y=s.position[1]+c.view.lateral+(1-2*a.side)*(c.view.width/2+a.a);
        b.d=2*(a.gate-.86);
        b.joint=a;
      }
    }
    return skill;
  }
  follow(v,vy,r,position,sim){
    const b=this.bypass;
    if(b?.joint&&v>0&&!vy&&!r){
      const gap=b.x+b.joint.gate-position[0],y=position[1];
      if(gap<0&&Math.abs(y)>=.032)return [Math.min(v,b.joint.v),Math.max(-.18,Math.min(.18,-1.35*y)),0];
      if(gap>=0)v=Math.min(v,b.joint.v+Math.max(0,2.2*(gap-.115)));
    }
    return super.follow(v,vy,r,position,sim);
  }
}
