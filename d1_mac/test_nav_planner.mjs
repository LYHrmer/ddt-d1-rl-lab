// node d1_mac/test_nav_planner.mjs [SITE]  (SITE adds the exported station)
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {makePlanner,floorBounds,navMethods} from './nav_planner.js';
import {hubDestinations,navTerrainNames} from './nav_map.js';

const point=(x,y)=>({x,y});
const start=point(0,0), goal=point(16,0);
const desk={x:4,y:0,hx:1,hy:1};
const planner=makePlanner([desk]);
for(const p of [undefined,null,point(NaN,0),point(1,Infinity),point(4,0),
                point(5.5,0),point(4,1.62),point(-2.5,1),point(18.5,0),point(0,-6.5),point(0,6.5)]){
  assert.equal(planner.free(p),false);
  assert.equal(planner.plan(start,p),null);
  assert.equal(planner.plan(p,goal),null);
}
assert.equal(planner.visible(start,goal),false);
assert.equal(planner.visible(point(1,1.62),point(7,1.62)),false);
assert.equal(planner.visible(start,start),true);
assert.equal(planner.visible(start,point(2.3,0)),true);
assert.equal(planner.visible(start,point(2.3,0),.10),false);
assert.deepEqual(planner.plan(start,start),[start,start]);
assert.deepEqual(planner.plan(start,point(-1.9,4.93)),[start,point(-1.9,4.93)]);

// A diagonal can sweep the rounded desk corner even with two clear endpoints.
for(const [offset,clear] of [[.85,false],[.90,true]]){
  const a=point(2,offset), b=point(4,2+offset);
  assert.ok(planner.free(a)&&planner.free(b));
  assert.equal(planner.visible(a,b),clear);
  assert.equal(planner.visible(b,a),clear);
  assert.equal(planner.free(point(3-.5*offset,1+.5*offset)),clear);
}

function checkRoute(boxes,a,b,extra=0) {
  const map=makePlanner(boxes), route=map.plan(a,b);
  assert.ok(route?.length>=2);
  assert.deepEqual(route[0],a);
  assert.deepEqual(route.at(-1),b);
  for(let i=1;i<route.length;i++){
    const p=route[i-1], q=route[i];
    assert.ok(map.visible(p,q,extra));
    // Independently sample the swept disk every centimetre.
    const steps=Math.ceil(Math.hypot(q.x-p.x,q.y-p.y)*100);
    for(let k=0;k<=steps;k++){
      const x=p.x+(q.x-p.x)*k/steps, y=p.y+(q.y-p.y)*k/steps;
      for(const o of boxes){
        const dx=Math.max(0,Math.abs(x-o.x)-o.hx);
        const dy=Math.max(0,Math.abs(y-o.y)-o.hy);
        assert.ok(Math.hypot(dx,dy)>map.radius+extra);
      }
    }
  }
  return route;
}

const detour=checkRoute([desk],start,goal,.15);
assert.ok(detour.length>2&&detour.length<=5);
// Replacing a target while moving must plan from the current pose.
const newStart=point(1.025,.32), newGoal=point(8.07,-2.14);
assert.deepEqual(planner.plan(newStart,newGoal),checkRoute([desk],newStart,newGoal));
assert.deepEqual(planner.plan(start,goal),detour);
const gates=gap=>[-1,1].map(sign=>({x:7,y:sign*(4+gap/2),hx:.4,hy:4}));
assert.equal(makePlanner(gates(1.20)).plan(start,goal),null);
checkRoute(gates(1.28),point(0,2),point(12,-2));
const touching=[{x:2,y:-3,hx:2,hy:4},{x:6,y:4,hx:2,hy:3}];
assert.equal(makePlanner(touching).plan(point(-1,4),point(12,-2)),null);
const slalom=[{x:2,y:-3,hx:1,hy:4},{x:8,y:3,hx:1,hy:4},{x:14,y:-3,hx:1,hy:4}];
checkRoute(slalom,start,goal);

if(process.argv[2]){
  const {courses}=JSON.parse(readFileSync(resolve(process.argv[2],'controller.json')));
  const {boxes}=courses.find(c=>c.id==='nav');
  assert.ok(!makePlanner(boxes).visible(start,goal));
  for(const p of [goal,point(16.5,4.5),point(12,-4.8)]){
    checkRoute(boxes,start,p,.10);
    checkRoute(boxes,p,start,.10);
  }
  const hub=courses.find(c=>c.id==='nav_hub');
  const map=makePlanner(hub.boxes,floorBounds(hub),hub.surfaces);
  const plans={};
  for(const method of Object.keys(navMethods)){
    assert.equal(map.plan(start,point(6,0),method),null);
    for(const b of Object.values(hubDestinations)){
      const found=map.search(start,b,method);
      if(b===hubDestinations.A)plans[method]=found;
      assert.deepEqual(found.path[0],start);
      assert.deepEqual(found.path.at(-1),b);
      for(let j=1;j<found.path.length;j++)assert.ok(map.visible(found.path[j-1],found.path[j]));
      assert.deepEqual(map.plan(start,b,method),found.path);
    }
    for(const kind of Object.keys(navTerrainNames)){
      const b=map.sampleGoal(start,kind,method);
      assert.ok(b&&map.search(start,b,method).kinds.includes(kind),method+' '+kind);
    }
  }
  assert.ok(plans.dijkstra.expanded>plans.astar.expanded);
  assert.ok(plans.calm.penalty<plans.astar.penalty);
  assert.ok(!plans.calm.kinds.includes('hump')&&plans.astar.kinds.includes('hump'));
  assert.throws(()=>map.plan(start,goal,'unknown'));
}
console.log('Navigation planner checks passed');
