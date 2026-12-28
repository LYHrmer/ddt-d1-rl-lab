import {Orbit} from './orbit_policy.js?v=3f8a44117552';
import {lateralSpace} from './jump_vision.js?v=3f8a44117552';

export function infer(layers,x){
  for(const [w,b] of layers){
    x=w.map((row,i)=>row.reduce((sum,a,j)=>sum+a*x[j],b[i]));
    if(x.length>1)x=x.map(Math.tanh);
  }
  return x[0];
}
export function align(net,y,yaw,vy){
  return infer(net.align,[10*Math.abs(y),10*Math.abs(y+2.7*yaw),
    10*Math.abs(y+1.8*vy),30*Math.abs(yaw)])>0;
}
export function selectSide(net,o,space){
  const bids=[0,1].map(i=>infer(net.route,[(space[2*i]-1.45)*1.6,(space[2*i+1]-1.45)*1.6,
    o[2]-1.3,(o[0]-.1)*3,o[1],o[4]*(1-2*i),o[6]-.6]));
  return Math.abs(bids[0]-bids[1])>net.deadband?+(bids[1]>bids[0]):+(o[4]>=0);
}
export function pace(net,y,yaw,vy,v){
  return infer(net.slow,[(y-1.26)*3,Math.abs(yaw)*30,Math.abs(vy)*6,v-.6])>0?2:0;
}

export class Arc extends Orbit{
  constructor(prior,net){
    super(prior);
    if(net?.version!=='arc-1')throw Error('Invalid Arc policy');
    this.arc=net;
    this.corrections=0;
  }
  request(c,v,vy,r,sim,s){
    if(!c.globalRoute&&!c.phase&&v>0&&!vy&&!r){
      if(this.turn!==c){
        this.turn=c;
        this.left=align(this.arc,s.position[1],sim.yaw,sim.ay)?65:0;
        if(this.left)this.corrections++;
      }
      if(this.left>0){
        this.left--;
        return 'recenter';
      }
    }
    const skill=super.request(c,v,vy,r,sim,s);
    if(skill==='detour'&&this.bypass&&!c.skill){
      const o=this.events.at(-1);
      o.space=lateralSpace(sim,c.view);
      const side=selectSide(this.arc,o.obs,o.space);
      o.action=side?'right':'left';
      this.bypass.y=s.position[1]+c.view.lateral+(1-2*side)*(c.view.width/2+.63);
    }
    return skill;
  }
  follow(v,vy,r,position,sim){
    const b=this.bypass,[x,y]=position;
    if(b&&v>0&&!vy&&!r&&b.x-x<-(.86+b.d/2)){
      b.pace??=pace(this.arc,Math.abs(y),sim.yaw,sim.ay,sim.speed);
      if(b.pace&&Math.abs(y)>=.032)return [Math.min(.13,v),Math.max(-.18,Math.min(.18,-y*1.35)),0];
    }
    return super.follow(v,vy,r,position);
  }
}
