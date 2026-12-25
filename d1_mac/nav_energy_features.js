// Geometric descriptors before motion. Neither a surface friction coefficient
// nor a future contact, arrival time, route ID or absolute position is used.
export function energyFeatures(plan,period=60,stops=0){
  const legs=[...plan.edges.map(e=>e.approach),plan.tail];
  const time=[20,40,60,80].includes(period)?period:60;
  const arm=plan.edges.map(e=>e.action).join('+')||'ground';
  let yaw=plan.legs[0].startYaw,prior=0,length=0,turn=0,squared=0,flips=0,restart=0;
  let slow=0,tight=0,peak=0,short=0,entry=0,align=0,last=0,tail=0,finalAngle=0;
  const bend=(angle,distance)=>{
    const delta=Math.atan2(Math.sin(angle-yaw),Math.cos(angle-yaw)),a=Math.abs(delta);
    // PointNavigator suppresses forward targets above .55 rad of heading error.
    const drop=Math.min(1,(a/.55)**2);
    turn+=a;squared+=a*a;peak=Math.max(peak,a);
    if(prior*delta<0)flips+=Math.min(a,Math.abs(prior));
    slow+=drop;tight+=a/Math.max(.35,distance);restart+=Number(a>=.55);
    prior=delta;yaw=angle;
    return a;
  };
  for(const [i,leg] of legs.entries()){
    for(let j=1;j<leg.length;j++){
      const a=leg[j-1],b=leg[j],dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy);
      if(d<.015)continue;
      const theta=bend(Math.atan2(dy,dx),d);
      if(j===1)entry+=theta;
      if(i===legs.length-1)tail+=theta;
      length+=d;last=d;finalAngle=theta;short+=Math.max(0,1-d);
    }
    if(plan.edges[i])align+=bend(plan.edges[i].yaw,last);
  }
  const actions=['roll','step','jump'].map(a=>Number(plan.edges.some(e=>e.action===a)));
  const floor=plan.legs.reduce((s,l)=>s+l.floor,0);
  const bends=plan.legs.reduce((s,l)=>s+l.bends,0);
  const path=[length,turn,squared,peak,flips,slow,tight,restart,short,entry,align,last,tail,finalAngle,floor,bends];
  return {arm,time,path,stops,actions};
}
