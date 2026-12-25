// Combinatorial cases that the station examples alone cannot distinguish.
import assert from 'node:assert/strict';
import {makePlanner,floorBounds} from './nav_planner.js';
import {linkDestinations} from './nav_map.js';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {planLinks} from './nav_links.js';
import {PointNavigator} from './nav_control.js';

const a={x:-4.5,y:2,yaw:0},b={x:12,y:2,yaw:180};
const bounds={xmin:-6,xmax:14,ymin:0,ymax:4};
const strip=(x,h)=>({x,y:2,kind:'hurdle',hx:.02,hy:.82,hz:h*.5,z:h*.5});
const rails=[strip(0,.05),strip(7,.11)];
const walls=rails.flatMap(({x})=>[.5,3.5].map(y=>({x,y,kind:'divider',hx:.15,hy:.5})));
const planner=makePlanner([...walls,...rails],bounds);
const forward=planLinks(planner,rails,a,b);
assert.equal(forward.ground,null);
assert.deepEqual(forward.selected.edges.map(e=>e.action),['step','jump']);
assert.deepEqual(planLinks(planner,rails,b,a).selected.edges.map(e=>e.sign),[-1,-1]);
assert.equal(planLinks(planner,rails,a,b,'ground').selected,null);
assert.equal(planLinks(planner,rails,a,b,'fast','astar',new Set([rails[0]])).selected,null);
const blocked=makePlanner([...walls,...rails,{x:7.7,y:2,kind:'desk',hx:.1,hy:.25}],bounds);
assert.equal(planLinks(blocked,rails,a,b,'fast').selected,null);
const slope=makePlanner([...walls,...rails],bounds,[{x:7.8,y:2,kind:'ramp',hx:.3,hy:.5}]);
assert.equal(planLinks(slope,rails,a,b).selected,null);
const high=[rails[0],strip(7,.20)];
assert.equal(planLinks(makePlanner([...walls,...high],bounds),high,a,b).selected,null);
const crowd=new PointNavigator(planner,'astar','density');
crowd.links=rails;
assert.equal(crowd.select({...a,speed:0,t:0},b),false);
assert.equal(crowd.trip,null);
const nav=new PointNavigator(planner);
nav.links=rails;
assert.ok(nav.select({...a,speed:0,t:0},b));
nav.cancel('manual');
assert.ok(!nav.active&&!nav.trip);
console.log('PASS two-way disconnected ground, chained actions, obstacle, slope, height, veto, people and takeover');
if(process.argv[2]){
  const site=JSON.parse(readFileSync(resolve(process.argv[2],'controller.json'),'utf8'));
  const hub=site.courses.find(c=>c.id==='nav_hub');
  let count=0;
  for(const [name,objects] of Object.entries(site.navChallenges.nav_hub)){
    if(!name.startsWith('link'))continue;
    const boxes=hub.boxes.concat(objects.filter(o=>o.kind!=='temporary'));
    const map=makePlanner(boxes,floorBounds(hub),hub.surfaces);
    const links=boxes.filter(o=>o.kind==='hurdle');
    for(const [key,goal] of Object.entries(linkDestinations)){
      if(key==='home')continue;
      const row=planLinks(map,links,{x:0,y:0,yaw:0},goal).selected;
      assert.ok(row&&map.free(goal),name+' '+key);
      assert.deepEqual(row.path.at(-1),goal);
      for(let i=1;i<row.path.length;i++){
        const a=row.path[i-1],b=row.path[i];
        assert.ok(map.visible(a,b)||row.edges.some(e=>e.exit===b&&e.entry.x===a.x&&e.entry.y===a.y));
      }
      count++;
    }
  }
  assert.equal(count,50);
  console.log('PASS',count,'hub waypoint plans');
}
