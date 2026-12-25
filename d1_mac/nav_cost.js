// Terminal-action Monte Carlo control. All scoring inputs come from the
// surveyed route and command period. No coordinates, scene IDs or live depth.
import {routeCostPolicy} from './results/nav_cost/policy.js';

export function predictRouteCost(p,period=60){
  const arm=p.edges.map(e=>e.action).join('+')||'ground';
  const policy=routeCostPolicy;
  const dt=[20,40,60,80].includes(period)?period:60;
  const head=policy.heads[dt+'/'+arm];
  if(!head)return null;
  const features=p.legs.flatMap(l=>[l.distance,l.turn,l.floor,l.bends])
    .concat(p.edges.map(e=>2*e.rail.hz),p.edges.map(e=>e.margin)).map(v=>+v.toFixed(6));
  const neighbors=head.samples.map(([x,q])=>{
    let d2=0,delta=0;
    for(let i=0;i<x.length;i++){
      d2+=((features[i]-x[i])/head.span[i])**2;
      if(i<4*p.legs.length&&i%4===0)delta+=features[i]-x[i];
    }
    return {d2,delta,q};
  }).sort((a,b)=>a.d2-b.d2);
  const value=i=>{
    let sum=0,total=0;
    for(const {d2,delta,q} of neighbors.slice(0,policy.k[i]??Math.max(...policy.k))){
      const weight=1/Math.max(d2,1e-18);
      sum+=weight*(q[i]-delta*(policy.cruise[i]??0));total+=weight;
    }
    return sum/total;
  };
  // Never use the final ground leg to infer whether a landing bay is clear.
  // Include approaches where all attempts were vetoed.
  const end=4*p.edges.length;
  let success=value(2),nearest=Infinity;
  for(const [x,rate] of head.approaches){
    let d2=0;
    for(let i=0;i<x.length;i++){
      const j=i<end?i:i+4;
      d2+=((features[j]-x[i])/head.span[j])**2;
    }
    if(d2<nearest){nearest=d2;success=rate}
  }
  return {seconds:Math.max(0,-value(0)),joules:Math.max(0,-value(1)),success,
    tilt:-value(3),settle:-value(4),supported:neighbors[0].d2<=1};
}

// Lexicographic constraints leave the chosen objective in seconds or joules.
// A route with no local support cannot displace a known safe ground path.
export function scoreRouteCosts(routes,preference,period){
  const model=routeCostPolicy;
  for(const p of routes){
    const q=p.pred=predictRouteCost(p,period);
    if(!q){
      p.seconds=p.joules=null;
      p.score=Infinity;
      continue;
    }
    p.seconds=q.seconds;p.joules=q.joules;
    const narrow=preference==='balanced'&&p.edges.some(e=>e.action==='jump'&&e.margin+1e-6<model.clearance);
    const reliable=q.success+1e-6>=model.completion&&q.tilt<=model.tilt+1e-6&&q.settle<=model.settle+1e-6;
    const admissible=!p.edges.length||q.supported&&reliable&&!narrow;
    p.score=admissible?(preference==='eco'?q.joules:q.seconds):Infinity;
  }
}
