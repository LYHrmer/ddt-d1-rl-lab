// Reconstruct both decisions on the same static map and join with independent
// terminal rollouts of *every* available arm, including single-edge routes.
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import assert from 'node:assert/strict';
import {makePlanner,floorBounds} from './nav_planner.js';
import {planLinks} from './nav_links.js';

const [site,dir,...files]=process.argv.slice(2);
const load=f=>readFileSync(f,'utf8').trim().split('\n').map(JSON.parse);
const data=JSON.parse(readFileSync(resolve(site,'controller.json'),'utf8'));
const hub=data.courses.find(c=>c.id==='nav_hub');
const start={x:-.005970711840677208,y:7.105924623204744e-8,yaw:-.000055641415331308237};
const option=p=>p.edges.map(e=>e.action).join('+')||'ground';
const key=r=>[r.map,r.dt,r.x,r.y].join('/');
const rows=files.length?files.flatMap(load):load(resolve(dir,'test.jsonl'));
const train=load(resolve(dir,'train.jsonl'));
const goals=new Set(train.map(r=>[r.x,r.y].join('/')));
const groups=new Map();
for(const r of rows){
  assert.ok(!goals.has([r.x,r.y].join('/')));
  assert.ok(r.engine==='native'&&r.completed&&r.choice===r.actual);
  if(!groups.has(key(r)))groups.set(key(r),new Map());
  groups.get(key(r)).set(r.choice,r);
}
assert.equal(rows.length,240);
assert.equal(groups.size,60);
const result=[];
for(const id of [...groups.keys()].sort()){
  const options=groups.get(id);
  const {map,dt,x,y}=options.get('ground');
  const boxes=hub.boxes.concat(data.navChallenges.nav_hub[map].filter(o=>o.kind!=='temporary'));
  const planner=makePlanner(boxes,floorBounds(hub),hub.surfaces);
  const links=boxes.filter(o=>o.kind==='hurdle');
  for(const pref of ['balanced','eco']){
    const metric=pref==='eco'?'joules':'seconds';
    const value=arm=>options.get(arm)[metric];
    const best=Math.min(...[...options.keys()].map(value));
    const pick=mode=>planLinks(planner,links,start,{x,y},pref,'astar',new Set(),{mode,period:dt});
    const prev=option(pick('legacy').selected);
    const {routes,selected}=pick('learned'),arm=option(selected);
    assert.deepEqual(routes.map(option).sort(),[...options.keys()].sort());
    for(const p of routes){
      assert.ok(Math.abs(options.get(option(p)).route.length-p.length)<1e-5);
      assert.ok(p.pred&&Number.isFinite(p.joules)&&Number.isFinite(p.seconds));
    }
    const split=x===15.5?'reference':[15.1,15.9,15.6,16.05].includes(x)?'development':'held';
    if(split==='reference'&&((pref==='eco'&&map==='linkHub')||(pref==='balanced'&&map!=='linkHub')))
      assert.equal(value(arm),best,id+' '+pref);
    result.push({split,map,dt,x,y,pref,metric,prev,arm,previous:value(prev),actual:value(arm),best,
      predicted:+selected[metric].toFixed(5),success:+selected.pred.success.toFixed(5)});
  }
}
const columns=Object.keys(result[0]);
const csv=[columns.join(','),...result.map(r=>columns.map(k=>r[k]).join(','))].join('\n')+'\n';
if(files.length){
  rows.sort((a,b)=>key(a).localeCompare(key(b))||a.choice.localeCompare(b.choice));
  writeFileSync(resolve(dir,'test.jsonl'),rows.map(r=>JSON.stringify(r)).join('\n')+'\n');
  writeFileSync(resolve(dir,'ranking.csv'),csv);
}else assert.equal(csv,readFileSync(resolve(dir,'ranking.csv'),'utf8'));
for(const split of ['reference','development','held']){
  for(const pref of ['balanced','eco']){
    const set=result.filter(r=>r.split===split&&r.pref===pref);
    const describe=k=>[set.filter(r=>r[k]===r.best).length,
      +(set.reduce((s,r)=>s+r[k]-r.best,0)/set.length).toFixed(4)];
    console.log(split,pref,set.length,'[optimal, mean regret]',describe('previous'),describe('actual'));
    for(const r of set.filter(r=>r.actual>r.best))
      console.log('miss',r.map,r.x,r.dt,r.arm,r.actual,r.best);
  }
}
