// node d1_mac/test_nav_rl_eval.mjs SITE [--baseline] > report.json
// Continuous queries on known maps. This checks the planned geometry, not
// physical tracking. Never resample a case based on a planner's result.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {performance} from 'node:perf_hooks';
import {floorBounds,makePlanner,navMethods} from './nav_planner.js';

const count=200, seeds={nav:738451,nav_hub:738452};
const methods=['astar','theta','calm'];
const rl=new Set(['qlearn','sarsa']);
if(!process.argv.includes('--baseline'))methods.push(...rl);
for(const m of methods)assert.ok(navMethods[m],'Missing planner '+m);
const {courses}=JSON.parse(readFileSync(resolve(process.argv[2],'controller.json'),'utf8'));
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const rounded=x=>Number(x.toFixed(5));
const mean=values=>values.length?rounded(values.reduce((x,y)=>x+y,0)/values.length):null;
function median(values){
  values.sort((a,b)=>a-b);
  return mean([values[(values.length-1)>>1],values[values.length>>1]]);
}

// Independent of all training nodes and route preferences. The only rejection
// criteria are geometry, minimum Euclidean distance and a blocked direct path.
function queries(map,bounds,seed,minDistance){
  const {xmin,xmax,ymin,ymax}=bounds;
  const uniform=()=>(seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32;
  const sample=()=>({x:xmin+uniform()*(xmax-xmin),y:ymin+uniform()*(ymax-ymin)});
  const pairs=[];
  for(let n=0;n<100000&&pairs.length<count;n++){
    const a=sample(),b=sample();
    if(map.free(a)&&map.free(b)&&distance(a,b)>=minDistance&&!map.visible(a,b))pairs.push([a,b]);
  }
  assert.equal(pairs.length,count);
  return pairs;
}

// Cross-check the entire swept disk independently of the planner's visibility
// code. Each inflated obstacle is two axis-aligned strips and four corner disks.
function collision(a,b,box,r){
  const {x,y,hx,hy}=box,dx=b.x-a.x,dy=b.y-a.y;
  if(Math.min(a.x,b.x)>x+hx+r||Math.max(a.x,b.x)<x-hx-r||
     Math.min(a.y,b.y)>y+hy+r||Math.max(a.y,b.y)<y-hy-r)return false;
  function strip(w,h){
    let lo=0,hi=1;
    for(const [u,v,s] of [[x-a.x,dx,w],[y-a.y,dy,h]]){
      if(!v){if(Math.abs(u)>s)return false;continue}
      lo=Math.max(lo,u/v-s/Math.abs(v));
      hi=Math.min(hi,u/v+s/Math.abs(v));
    }
    return lo<=hi;
  }
  if(strip(hx+r,hy)||strip(hx,hy+r))return true;
  const d2=dx*dx+dy*dy;
  for(const u of [x-hx,x+hx])for(const v of [y-hy,y+hy]){
    const t=d2?Math.max(0,Math.min(1,((u-a.x)*dx+(v-a.y)*dy)/d2)):0;
    if(Math.hypot(u-a.x-t*dx,v-a.y-t*dy)<=r)return true;
  }
  return false;
}

function validate(result,start,goal,map,boxes,m){
  const {path,learnedSteps}=result;
  if(!path)return 'no_path';
  if(!Array.isArray(path)||path.length<2||path.some(p=>!map.free(p)))return 'invalid_point';
  if(distance(start,path[0])>1e-8||distance(goal,path.at(-1))>1e-8)return 'wrong_endpoint';
  let length=0,penalty=0;
  for(let i=1;i<path.length;i++){
    const a=path[i-1],b=path[i];
    if(boxes.some(box=>collision(a,b,box,map.radius)))return 'collision';
    length+=distance(a,b);
    penalty+=map.exposure(a,b);
  }
  if(!(Math.abs(length-result.length)<1e-7&&Math.abs(penalty-result.penalty)<1e-7))return 'invalid_metric';
  if(rl.has(m)&&(!Number.isInteger(learnedSteps)||learnedSteps<0))return 'invalid_step_count';
  return null;
}

const report={countPerMap:count,maps:{}};
for(const [id,seed] of Object.entries(seeds)){
  const course=courses.find(c=>c.id===id),bounds=floorBounds(course);
  const map=makePlanner(course.boxes,bounds,course.surfaces);
  const minDistanceM=rounded(.35*(bounds.xmax-bounds.xmin));
  const pairs=queries(map,bounds,seed,minDistanceM);
  const rows=pairs.map(([a,b],i)=>{
    const row={};
    // Rotate call order. Each single search includes its own lazy setup, but
    // excludes validation. Failures remain in the timing and success counts.
    for(let k=0;k<methods.length;k++){
      const m=methods[(i+k)%methods.length];
      const t=performance.now(),result=map.search(a,b,m),ms=performance.now()-t;
      row[m]={...result,ms,failure:validate(result,a,b,map,course.boxes,m)};
    }
    return row;
  });
  const common=rows.filter(row=>methods.every(m=>!row[m].failure));
  const summary=report.maps[id]={seed,minDistanceM,commonValid:common.length,methods:{}};
  for(const m of methods){
    const valid=rows.filter(row=>!row[m].failure);
    const stats=summary.methods[m]={
      valid:valid.length,validPct:100*valid.length/count,
      meanLengthM:mean(common.map(row=>row[m].length)),
      meanRatioToAstar:mean(common.map(row=>row[m].length/row.astar.length)),
      meanPenalty:mean(common.map(row=>row[m].penalty)),
      medianMs:median(rows.map(row=>row[m].ms))
    };
    if(rl.has(m)){
      stats.usedPolicy=valid.filter(row=>row[m].learnedSteps>0).length;
      stats.meanLearnedSteps=mean(common.map(row=>row[m].learnedSteps));
      if(!stats.usedPolicy)process.exitCode=1;
    }
    if(valid.length<count){
      stats.failures=rows.flatMap((row,i)=>row[m].failure?[[i,row[m].failure]]:[]);
      process.exitCode=1;
    }
  }
}
console.log(JSON.stringify(report,null,2));
