// Offline, one decision per episode. Each route and bend-control profile
// receives the full return, including alignment, take-off and stopping.
// Usage: node d1_mac/p0_train.mjs train.jsonl output_directory
import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';

export function fitP0(rows,{domains=true,motor=true,risk=true,steer=true}={}){
  const samples=new Map(),matched=new Map(),profiles=[],contests=new Map();
  for(const r of rows){
    const [split,group,noisy,arm,idx]=r.name.split('-');
    assert.ok(split==='train'||split==='focus');
    assert.equal(r.features.arm,arm);
    assert.equal(r.features.time,r.dt);
    assert.ok(r.meters.length===9&&r.holds===0&&r.stops===0);
    if(!domains&&+noisy||!steer&&+idx)continue;
    profiles[+idx]=r.profile;
    const p=r.features.path;
    // Pool route descriptions, never the destination, scenario name or
    // actual friction. Map variants can have exactly the same approach.
    const x=[p[0],p[1],p[3],p[14]];
    const key=[r.dt,arm,idx,...x].join('/');
    if(!samples.has(key))samples.set(key,{arm,time:r.dt,i:+idx,x,returns:[],n:0});
    const bucket=samples.get(key);
    bucket.n++;
    if(!r.completed||r.meters.some(m=>m[4]>0))continue;
    const pack=r.meters.slice(1);
    const costs=motor?pack.map(m=>m[0]):pack.map(()=>r.work);
    bucket.returns.push({costs,peaks:pack.map(m=>m[2]),nominal:r.meters[0][0],
      work:r.work,seconds:r.seconds,distance:r.distance});
    const k=split+'/'+group+'/'+noisy;
    if(!matched.has(k))matched.set(k,[]);
    matched.get(k).push(costs);
    // Each mechanical draw gets one vote, irrespective of how many
    // electrical profiles are re-integrated over that same physical path.
    if(+noisy===Number(domains)){
      if(!contests.has(k))contests.set(k,{dt:r.dt,actions:{}});
      const a=contests.get(k).actions;
      if(!a[arm])a[arm]={x,costs};
      else a[arm].costs=costs.map((v,i)=>Math.min(a[arm].costs[i],v));
    }
  }
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
  const quantile=(v,q)=>v.slice().sort((a,b)=>a-b)[Math.floor(q*(v.length-1))];
  // Estimate the energy resolution from variation of paired differences.
  // Common motor draws cancel much of the scale uncertainty.
  const gaps=[],shifts=[];
  for(const actions of matched.values()){
    for(let i=0;i<actions.length;i++)for(let j=0;j<i;j++){
      const ds=actions[i].map((v,k)=>v-actions[j][k]),delta=mean(ds);
      for(const d of ds)gaps.push(Math.abs(d-delta));
    }
  }
  // Compare the same action pair under a nominal and a perturbed plant.
  // The peak-priority mode covers the observed median change in the gap.
  for(const [id,actions] of matched){
    if(!/^train\/\d+\/0$/.test(id))continue;
    const other=matched.get(id.slice(0,-1)+'1');
    if(!other||other.length!==actions.length)continue;
    for(let i=0;i<actions.length;i++)for(let j=0;j<i;j++){
      actions[i].forEach((v,k)=>shifts.push(Math.abs(v-actions[j][k]-other[i][k]+other[j][k])));
    }
  }
  const bank={};
  for(const {arm,time,i,x,returns:rs,n} of samples.values()){
    const k=time+'/'+arm+'/'+i;
    const samples=bank[k]??=[];
    if(!rs.length){samples.push({x,ok:0,n});continue}
    const cost=rs.flatMap(r=>r.costs).sort((a,b)=>b-a);
    const peak=rs.flatMap(r=>r.peaks);
    const avg=k=>mean(rs.map(r=>r[k]));
    samples.push({x,ok:rs.length,n,mean:mean(cost),tail:mean(cost.slice(0,Math.ceil(cost.length/4))),
      peak:quantile(peak,.9),nominal:avg('nominal'),seconds:avg('seconds'),distance:avg('distance'),work:avg('work')});
  }
  const pairs=[];
  for(const {dt,actions} of contests.values()){
    const arms=Object.keys(actions).sort();
    for(let i=0;i<arms.length;i++)for(let j=0;j<i;j++){
      const a=actions[arms[i]],b=actions[arms[j]];
      pairs.push({dt,a:arms[i],b:arms[j],x:a.x,y:b.x,
        win:mean(a.costs.map((v,t)=>v===b.costs[t] ? .5 : Number(v<b.costs[t])))});
    }
  }
  const tie=risk?quantile(gaps,.5):0;
  return {profiles,bank,risk,tie,peakTie:shifts.length?Math.max(tie,quantile(shifts,.5)):tie,pairs};
}

if(process.argv[1]?.endsWith('/p0_train.mjs')){
  const [path,out,focus]=process.argv.slice(2);
  const data=[path,focus].filter(Boolean).flatMap(f=>readFileSync(f,'utf8').trim().split('\n').map(JSON.parse));
  assert.equal(data.length,focus?256:192);
  assert.equal(new Set(data.map(r=>r.name)).size,data.length);
  const model=fitP0(data);
  mkdirSync(out,{recursive:true});
  writeFileSync(join(out,'policy.js'),'export const p0Policy='+JSON.stringify(model)+';\n');
  console.log({samples:data.length,arms:Object.keys(model.bank).length,tieJ:model.tie});
}
