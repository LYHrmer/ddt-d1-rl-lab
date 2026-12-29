// Conditional feedback at the turn entrance, only deployed on development gain.
import {infer} from './arc_policy.js?v=824bb051ab4b';

export function selectTrim(net,z,plan,pos,vy,speed,yaw){
  const sign=1-2*plan.side,x=plan.gate,dx=z[1]-x,dy=Math.abs(pos)-z[2];
  const rate=Math.max(.04,plan.brake),clip=u=>Math.min(2,Math.max(-2,u));
  const features=[clip((dx-.57)*6),clip((dy+.08)*3),clip((dx-.42-Math.max(0,dy+.09)*rate/.17)*6),
    (x-z[0]-.37)*18,(speed-.1)*6,sign*vy*2,sign*yaw*20,(z[0]-.45)*2,(plan.a-.315)*40,(z[3]-.68)*4];
  if(features[2]>=.85||features[1]<=-.98)return 0;
  const values=net.arms.map(m=>m.reduce((sum,w)=>sum+infer(w,features),0)/m.length);
  const best=Math.max(...values);
  return best>net.cut?values.indexOf(best)+1:0;
}
