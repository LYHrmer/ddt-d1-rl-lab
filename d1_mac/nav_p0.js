import {p0Policy} from './results/nav_p0/policy.js';
import {energyFeatures} from './nav_energy_features.js';

// Look up an action's return in a neighbourhood of comparable approach
// lengths, total turn, sharpest bend and floor exposure. Physical parameters
// only enter the simulator. An unsupported comparison keeps the old plan.
function p0Distance(x,p){
  return ((x[0]-p[0])/1.6)**2+((x[1]-p[1])/1.4)**2+((x[2]-p[3])/.45)**2+((x[3]-p[14])/.35)**2;
}

export function p0Return(f,i,policy=p0Policy){
  const bank=policy.bank[f.time+'/'+f.arm+'/'+i];
  if(!bank||f.stops)return null;
  const p=f.path;
  const q={mean:0,tail:0,peak:0,nominal:0,seconds:0,distance:0,work:0};
  let weight=0,attempts=0,successes=0;
  for(const r of bank){
    const d2=p0Distance(r.x,p);
    if(d2>4)continue;
    attempts+=r.n;successes+=r.ok;
    if(r.ok===0)continue;
    const w=r.ok/(1+d2);
    for(const k of Object.keys(q))q[k]+=w*r[k];
    weight+=w;
  }
  if(!weight||successes!==attempts)return null;
  for(const k of Object.keys(q))q[k]/=weight;
  q.value=policy.risk?(q.mean+q.tail)/2:q.mean;
  q.i=i;
  return q;
}

// Resolve near ties from the fraction of matched domains in which a route
// could win. Preserve the lower power choice inside one standard error.
function p0Paired(a,b,policy){
  let n=0,sum=0,sq=0;
  for(const s of policy.pairs){
    if(s.dt!==a.time)continue;
    const reverse=s.a===b.arm&&s.b===a.arm;
    if(!reverse&&(s.a!==a.arm||s.b!==b.arm))continue;
    const d=p0Distance(reverse?s.y:s.x,a.path)+p0Distance(reverse?s.x:s.y,b.path);
    if(d>8)continue;
    const w=1/(1+d);
    n+=w;sum+=w*(reverse?1-s.win:s.win);sq+=w*w;
  }
  if(!n)return 0;
  const margin=sum/n-.5;
  return Math.abs(margin)>.5*Math.sqrt(sq)/n?Math.sign(margin):0;
}

export function scoreP0(routes,period,stops=0,policy=p0Policy,mode='robust'){
  if(![40,60].includes(period)||stops)return false;
  if(mode==='mean')policy={...policy,risk:false,tie:0};
  const lowPeak=mode==='peak';
  const eligible=routes.filter(p=>Number.isFinite(p.score));
  if(eligible.length<2||eligible.some(p=>!p.pred?.energySupported))return false;
  const plans=[];
  for(const p of eligible){
    const f=energyFeatures(p,period,stops);
    const choices=policy.profiles.map((_,i)=>p0Return(f,i,policy)).filter(Boolean);
    if(!choices.length)return false;
    const q=choices.sort((a,b)=>a.value-b.value)[0];
    plans.push({p,q,f,wins:0});
  }
  const minimum=Math.min(...plans.map(({q})=>q.value));
  const tie=lowPeak?policy.peakTie:policy.tie;
  const close=plans.filter(({q})=>q.value<=minimum+tie);
  if(!lowPeak&&policy.risk&&policy.pairs){
    for(const a of close)for(const b of close)if(a!==b)a.wins+=p0Paired(a.f,b.f,policy);
  }
  const best=close.slice().sort((a,b)=>b.wins-a.wins||a.q.peak-b.q.peak||a.q.value-b.q.value)[0];
  for(const entry of plans){
    const {p,q}=entry;
    p.profile=policy.profiles[q.i];
    p.pred.p0={...q,paired:best.wins>0,tie:close.length>1&&close.includes(entry)?tie:0};
    p.pred.tieJ=0;
    p.score=q.value;
    p.preferred=entry===best;
    p.joules=q.work;p.seconds=q.seconds;
  }
  return true;
}
