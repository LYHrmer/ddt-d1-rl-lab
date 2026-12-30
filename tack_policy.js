import {selectTrim} from './tack_trim.js?v=0e17ab2a2d74';
// Browser twin of tack_policy.py. Inputs are camera rays and on-board state.
import {Sail} from './sail_policy.js?v=0e17ab2a2d74';

export function perceive(points,dx,dy){
  const m=[1.26,2.72,2.54,2.72,2.54];
  for(let i=0;i<points.length;i+=3){
    const u=points[i]-dx,v=points[i+1]-dy,h=points[i+2];
    if(Math.abs(v)<.30&&h>-.235&&u>.34&&u<m[0])m[0]=u;
    if(h>-.045&&u>.41&&u<2.72&&Math.abs(v)>.34&&Math.abs(v)<2.54){
      const j=v>0?1:3;
      m[j]=Math.min(m[j],u);m[j+1]=Math.min(m[j+1],Math.abs(v));
    }
  }
  if(m[0]===1.26)m[0]=0;
  return m.map(x=>Math.round(x*1000)/1000);
}

export function state(o,pre,now,i,d=1.25,pos=-o[4],speed=o[6],vy=0,yaw=0){
  const sign=1-2*i,t=now[0]||pre[0],j=1+2*i;
  return [Math.max(o[1]/2,t?t+.16:0),Math.min(pre[j],now[j]),Math.min(pre[j+1],now[j+1]),
    o[2]/2,sign*o[4],o[6],d,sign*pos-o[2]/2,sign*vy,sign*yaw,speed,o[1]];
}

const clip=x=>Math.min(2,Math.max(-2,x));
function features(z,[a,g,v,b],mid){
  const [rear,x,y,edge,off,speed,dx,lateral,vy,yaw,vx,depth]=z;
  const clear=[[.415,.063],[.285,.245],[.145,.26]].map(([front,half])=>
    y-edge-a-half+Math.max(0,x-rear-g-front-.025)*.17/v);
  const input=[clip(Math.min(...clear)*6),...clear.map(t=>clip(t*5)),
    clip((x-rear-.96)*2),clip((y-edge-.55)*3),(rear-.5)*1.5,(edge-.67)*4,off*11,
    (speed-.6)*3,depth*3,(a-.315)*38,(g-.38)*10,(v-.14)*8,(b-.18)*12];
  if(mid)input.push(clip(lateral*6),clip(vy*1.5),clip(yaw*24),clip((vx-.31)*6));
  return input;
}

function scores(z,net,mid){
  const m=mid?net.mid:net.first,[risk,price]=net.params;
  const dot=(w,a)=>w.reduce((s,u,j)=>s+u*a[j],0);
  return net.actions.map(a=>{
    const x=features(z,a,mid);
    let cost=0;
    const ps=m.w.map((w,i)=>{
      const h=w.map((r,j)=>Math.tanh(dot(r,x)+m.b[i][j]));
      const l=dot(m.out[i][0],h)+m.bias[i][0];
      cost+=clip(dot(m.out[i][1],h)+m.bias[i][1]);
      return 1/(1+Math.exp(-Math.min(45,Math.max(-45,l))));
    });
    const mu=ps.reduce((v,t)=>v+t,0)/ps.length;
    return mu-risk*Math.sqrt(ps.reduce((v,t)=>v+(t-mu)**2,0)/ps.length)-price*cost/ps.length;
  });
}

export function direction(o,pre,net){
  const q=[0,1].map(i=>Math.max(...scores(state(o,pre,pre,i),net,false)));
  return +(q[1]>q[0]);
}
export function option(z,net){
  const q=scores(z,net,true);
  return q.indexOf(Math.max(...q));
}

export class Tack extends Sail{
  constructor(w,cloud){
    super(w,cloud);
    if(w.tack?.version!=='tack-1')throw Error('Invalid Tack controller');
    this.netT=w.tack;
    this.trim=w.tackTrim;
  }
  request(c,x,y,r,sim,s){
    const n=this.events.length,skill=super.request(c,x,y,r,sim,s);
    if(this.events.length>n&&skill==='detour'&&this.bypass){
      const pre=perceive(this.cloud(sim),c.view.distance,c.view.lateral);
      this.profile=null;
      if(pre[1]<2.72&&pre[3]<2.72){
        const e=this.events.at(-1),side=direction(e.obs,pre,this.netT);
        e.action=side?'right':'left';
        this.bypass.tack={pre,o:e.obs,side,cy:s.position[1]+e.obs[4]};
      }
    }
    return skill;
  }
  follow(v,vy,r,position,sim){
    const b=this.bypass,p=b?.tack;
    if(!p||v<=0||vy||r)return super.follow(v,vy,r,position,sim);
    const d=b.x-position[0],y=position[1],{pre,o,cy,side}=p,sign=1-2*side;
    if(d<=1.25&&!p.plan){
      const now=perceive(this.cloud(sim),d,cy-y);
      const z=state(o,pre,now,side,d,y-cy,sim.speed,sim.ay,sim.yaw);
      const k=option(z,this.netT),[a,g,brake,cruise,lead]=this.netT.actions[k];
      p.z=z;
      this.profile=p.plan={side,k,a,gate:z[0]+g,brake,v:cruise,lead};
    }
    if(!p.plan){
      const gap=cy+sign*(o[2]/2+.32)-y;
      return [Math.min(v,.70,Math.max(.10,(d-.56)*.16/Math.max(.05,Math.abs(gap)))),sign*.18,0];
    }
    const {a,gate,brake,v:cruise,lead}=p.plan,gap=cy+sign*(o[2]/2+a)-y;
    const left=d+gate,limit=u=>Math.max(-.18,Math.min(.18,u));
    if(left>=0){
      let x=Math.min(.70,v);
      if(d>.40&&Math.abs(gap)>.055)x=Math.min(x,Math.max(.082,(d-lead)*.17/Math.abs(gap)));
      return [Math.min(x,brake+2.6*Math.max(0,left-.125)),Math.abs(gap)>.012?limit(gap*1.72):0,0];
    }
    if(Math.abs(y)<.032){this.bypass=null;return [v,vy,r]}
    if(p.start==null){
      p.start=Math.abs(y);
      p.plan.trim=selectTrim(this.trim,p.z,p.plan,y,sim.ay,sim.speed,sim.yaw);
      p.plan.cap=this.trim.caps[p.plan.trim];
    }
    const vx=Math.abs(y)>Math.max(.32,p.start-.53)?brake:cruise;
    const extra=p.plan.cap&&Math.abs(y)>Math.max(.15,p.z[2]-.36)?p.plan.cap:v;
    return [Math.min(v,extra,vx,Math.max(.078,.078+(2.08+d)*.84)),limit(-y*1.55),0];
  }
}
