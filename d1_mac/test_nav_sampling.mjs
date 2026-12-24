// node d1_mac/test_nav_sampling.mjs [SITE]
// SITE exercises every ordered pair of preset destinations in both real maps.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {makePlanner} from './nav_planner.js';
import {makeSampling} from './nav_sampling.js';

const hall={xmin:-3,xmax:19,ymin:-7,ymax:7},point=(x,y)=>({x,y});
const start=point(0,0),goal=point(16,0),desk={x:4,y:0,hx:1,hy:1};
function problem(boxes,bounds=hall){
  const geo=makePlanner(boxes,bounds);
  return {geo,plan:makeSampling({...geo,bounds})};
}
function check({geo,plan},method,a,b,extra){
  const result=plan(method,a,b);
  const {path,expanded}=result;
  assert.ok(path&&path.length>=2,method+' missing route');
  assert.deepEqual(path[0],a);
  assert.deepEqual(path.at(-1),b);
  if(!geo.visible(a,b)){
    assert.ok(path.length>=3);
    assert.ok(Number.isInteger(expanded)&&expanded>0);
  }
  for(let i=1;i<path.length;i++)assert.ok(geo.visible(path[i-1],path[i],extra));
  assert.deepEqual(plan(method,a,b),result,method+' repeatability');
  return path;
}
const methods=['prm','rrt'];
const detour=problem([desk]),blocked=problem([{...desk,hy:7}]);
const paths=[];
for(const method of methods){
  assert.deepEqual(detour.plan(method,start,start),{path:[start,start],expanded:0});
  assert.equal(detour.plan(method,start,point(4,0)).path,null);
  assert.equal(detour.plan(method,point(NaN,2),goal).path,null);
  assert.equal(detour.plan(method,start,point(24,7)).path,null);
  assert.equal(blocked.plan(method,start,goal).path,null);
  const path=check(detour,method,start,goal,.22);
  const snapshot=structuredClone(path);
  paths.push(snapshot);
  // Mutating returned points or connecting a different endpoint must leave
  // the cached static graph and the initial query unchanged.
  path[1].x=Infinity;
  check(detour,method,point(2.30,0),goal,0);
  assert.deepEqual(detour.plan(method,start,goal).path,snapshot);
}
assert.notDeepEqual(...paths);
if(process.argv[2]){
  const {courses}=JSON.parse(readFileSync(resolve(process.argv[2],'controller.json')));
  for(const [id,targets] of [
    ['nav',[[16,0],[16.5,4.5],[12,-4.8]]],
    ['nav_hub',[[55,0],[51,16],[43,-16],[24,8],[12,-9]]]
  ]){
    const {boxes,width,profile}=courses.find(c=>c.id===id);
    const bounds={xmin:profile[0][0],xmax:profile.at(-1)[0],ymin:-width/2,ymax:width/2};
    const map=problem(boxes,bounds);
    const points=[start,...targets.map(([x,y])=>point(x,y))];
    for(const method of methods){
      let pairs=0;
      for(const a of points)for(const b of points)if(a!==b){
        check(map,method,a,b,.22);
        pairs++;
      }
      console.log(id,method,pairs,'ordered pairs with 22 cm tracking reserve');
    }
  }
}
console.log('Sampling planner checks passed');
