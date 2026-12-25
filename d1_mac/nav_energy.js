// Models exported by route_energy_train.py. Predict motion first, then
// estimate conditional wheel and leg energy from that predicted motion.
import {energyPolicy} from './results/nav_energy/policy.js';
import {energyFeatures} from './nav_energy_features.js';

export function predictDriveEnergy(f,policy=energyPolicy){
  const {path:x,time,arm,stops,actions}=f;
  const head=policy.groups[time+'/'+arm];
  if(!head)return {energySupported:false};
  const neighbors=head.map(([point,target])=>{
    const d2=point.reduce((s,v,i)=>s+((v-x[i])/policy.scale[i])**2,0);
    return {d2,point,target};
  }).sort((a,b)=>a.d2-b.d2);
  const {k,rate}=policy;
  const local=Array(6).fill(0);
  let total=0;
  for(const {d2,point,target} of neighbors.slice(0,k)){
    const w=1/Math.max(d2,1e-12);
    for(let i=0;i<local.length;i++)local[i]+=w*(target[i]+rate[i]*(x[0]-point[0]));
    total+=w;
  }
  for(let i=0;i<local.length;i++)local[i]/=total;
  const linear=(model,v)=>model.rows.map(row=>v.reduce((s,u,i)=>
    s+row[i]*(u-model.mean[i])/model.scale[i],row.at(-1)));
  const z=[...x,...actions,stops,...[20,40,80].map(d=>Number(d===time))];
  const motion=linear(policy.motion,z);
  const power=linear(policy.power,[...z,...motion]);
  const v=[...motion,...power].map((a,i)=>Math.max(0,
    (1-policy.mix[i])*(local[i]+stops*policy.stop[i])+policy.mix[i]*a));
  const [turn,starts,slipM,wheelJ,legJ,positiveJ]=v;
  return {energySupported:neighbors[0].d2<=policy.support&&stops>=0&&stops<=policy.maxStops,
    electricJ:wheelJ+legJ,slipM,wheelJ,legJ,positiveJ,turn,starts,stops};
}

// Never compare mechanical work on one route with motor-side input on another.
// Geometry, camera, success and posture constraints stay with the base planner.
export function scoreDriveEnergy(routes,preference,period=60,stops=0){
  for(const p of routes){
    if(p.pred)Object.assign(p.pred,predictDriveEnergy(energyFeatures(p,period,stops)));
  }
  if(preference!=='eco')return;
  const eligible=routes.filter(p=>Number.isFinite(p.score));
  if(eligible.length<2||eligible.some(p=>!p.pred?.energySupported||!Number.isFinite(p.pred.electricJ)))return;
  const minimum=Math.min(...eligible.map(p=>p.pred.electricJ));
  const close=eligible.filter(p=>p.pred.electricJ<=minimum+energyPolicy.tieJ);
  for(const p of eligible){
    const tie=close.length>1&&close.includes(p);
    p.pred.tieJ=tie?energyPolicy.tieJ:0;
    p.score=tie?minimum:p.pred.electricJ;
  }
}

// Update only the chosen route after measuring the first two metres.
// Compare against turns with the same initial heading and navigation clock.
export function refineDriveEnergy(pred,period,heading,distance,slipM){
  if(!pred?.energySupported||distance<2||!Number.isFinite(slipM)||slipM<0)return null;
  const base=energyPolicy.grip.find(([t,a])=>t===period&&Math.abs(a-heading)<1e-4);
  if(!base)return null;
  const [,,normal,high,slope,slide]=base;
  const excess=Math.min(high-normal,Math.max(0,slipM/distance-normal));
  let delta=slope*excess;
  if(pred.stops===0){
    const ratio=excess/(high-normal),knots=energyPolicy.cruise;
    const j=knots.findIndex(([x])=>x>=ratio);
    if(j<0)delta=knots.at(-1)[1];
    else if(j===0)delta=0;
    else{
      const [x,y]=knots[j-1],[u,v]=knots[j];
      delta=y+(v-y)*(ratio-x)/(u-x);
    }
  }
  return {electricJ:Math.max(0,pred.electricJ+delta),
    slipM:Math.max(slipM,pred.slipM+slide*excess)};
}
