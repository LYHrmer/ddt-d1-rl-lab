// node d1_mac/test_nav_rl.mjs SITE
// Verify the deployed byte tables independently of the training Q values.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {makeNavSpace} from './nav_space.js';
import {makeLearnedRouter,navLayoutKey} from './nav_rl.js';
import {navPolicies} from './results/nav/rl_policy.js';
import {floorBounds,makePlanner} from './nav_planner.js';

const {courses}=JSON.parse(readFileSync(resolve(process.argv[2],'controller.json')));
const start={x:0,y:0};
for(const id of ['nav','nav_hub']){
  const c=courses.find(c=>c.id===id);
  const bounds=floorBounds(c),space=makeNavSpace(c.boxes,bounds,c.surfaces);
  const planner=makePlanner(c.boxes,bounds,c.surfaces);
  const goal={x:id==='nav'?16:55,y:0};
  assert.ok(!space.visible(start,goal));
  const policy=navPolicies.find(p=>p.key===navLayoutKey(space));
  const {nodes}=policy,n=nodes.length;
  for(const method of ['qlearn','sarsa']){
    const data=Buffer.from(policy[method],'base64');
    assert.equal(data.length,4*n*n);
    const broken=Buffer.from(data),checked=new Set();
    for(let g=0;g<n;g++){
      const get=i=>data.readUInt16LE(4*(g*n+i));
      assert.equal(get(g),g);
      assert.equal(data.readUInt16LE(4*(g*n+g)+2),0);
      for(let i=0;i<n;i++){
        // Corrupt each action to a self-loop, preserving the endpoint scores.
        broken.writeUInt16LE(i,4*(g*n+i));
        const j=get(i);
        assert.ok(j<n);
        if(i===g)continue;
        if(!checked.has(i*n+j)){
          assert.ok(space.visible(nodes[i],nodes[j],id==='nav'?.22:.30));
          checked.add(i*n+j);
        }
        let k=i,hops=0;
        while(k!==g&&hops++<n)k=get(k);
        assert.equal(k,g,'A deployed policy loops');
      }
    }
    const result=planner.search(start,goal,method);
    assert.ok(result.path&&result.learnedSteps>0);
    assert.equal(planner.search(start,{x:.1,y:0},method).learnedSteps,0);
    assert.equal(planner.plan(start,{x:NaN,y:1},method),null);
    for(const encoded of ['','x','AAA=',broken.toString('base64')]){
      const route=makeLearnedRouter(space,[{...policy,[method]:encoded}]);
      assert.equal(route(start,goal,method).path,null);
    }
    // A changed world still has a path, but no matching policy.
    const edited=makePlanner(c.boxes,{...bounds,xmax:bounds.xmax+.01},c.surfaces);
    assert.ok(edited.plan(start,goal,'astar'));
    assert.equal(edited.plan(start,goal,method),null);
    console.log(id,method,n*(n-1),'directed pairs verified');
  }
}
