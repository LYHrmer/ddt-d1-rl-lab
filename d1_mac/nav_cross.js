// The option policy sees the optical estimate and integrated velocity only.
import {crossWeights} from './results/nav_jump_rl/choice.js';
const crossOptions=['roll','step','jump','detour'];
export function crossingObs(rail,speed){
  if(!rail)return null;
  const {height,depth,width,distance,landing}=rail;
  const obs=[height,depth,width,distance,speed,landing==='clear'?1:0];
  return obs.every(Number.isFinite)&&Math.min(height,depth,width,distance)>0?obs:null;
}
export function crossingPlan(boxes,r){
  // Remove every test object. Only put a measured footprint back into A*.
  // If landing is hidden, also reserve the unseen rollout interval.
  const known=boxes.filter(b=>b.kind!=='hurdle');
  if(crossingObs(r.rail,r.speed)){
    const b=r.rail,extra=b.landing==='clear'?0:.92;
    known.push({kind:'hurdle',x:r.x+b.distance+extra/2,y:r.y+b.lateral,
      hx:(b.depth+extra)/2+.035,hy:Math.max(b.width/2+.08,extra?.95:0),hz:b.height/2,z:b.height/2});
  }
  return known;
}
export function chooseCrossing(obs){
  if(!obs)return 'detour';
  const {centre,scale,hidden,out}=crossWeights;
  const x=obs.map((v,i)=>(v-centre[i])/scale[i]);
  const layer=(rows,inputs)=>rows.map(row=>inputs.reduce((s,v,i)=>s+v*row[i],row.at(-1)));
  const score=layer(out,layer(hidden,x).map(Math.tanh));
  return crossOptions[score.indexOf(Math.max(...score))];
}
