// Score frozen planners with the same realised set of routes, controllers
// and hidden motor draws. Route hits marginalise over the two driving styles.
// node d1_mac/test_p0_eval.mjs SITE [--write]
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {makePlanner,floorBounds} from './nav_planner.js';
import {planLinks} from './nav_links.js';
import {energyFeatures} from './nav_energy_features.js';
import {p0Policy} from './results/nav_p0/policy.js';
import {fitP0} from './p0_train.mjs';

const root='d1_mac/results/nav_p0/';
const cfg=JSON.parse(readFileSync(resolve(process.argv[2],'controller.json'),'utf8'));
const base=cfg.courses.find(c=>c.id==='nav_hub');
// Common settled simulator state, recorded before any perturbation is applied.
const start={x:-.005970711840677208,y:7.105924623204744e-8,yaw:-.000055641415331308237};
const data=split=>readFileSync(root+split+'.jsonl','utf8').trim().split('\n').map(JSON.parse);
const train=data('train').concat(data('focus'));
assert.deepEqual(fitP0(train),p0Policy);
const models={
  previous:null,
  first:{...fitP0(data('train')),pairs:[]},
  nominalWork:fitP0(train,{domains:false,motor:false,risk:false}),
  randomWork:fitP0(train,{motor:false,risk:false}),
  randomBattery:fitP0(train,{risk:false}),
  noDomains:fitP0(train,{domains:false}),
  noMotor:fitP0(train,{motor:false}),
  noSteer:fitP0(train,{steer:false}),
  peak:p0Policy,
  robust:p0Policy
};
const results={},cases=['split,group,site,periodMs,x,y,policy,action,profile,success,seconds,distance,avgJ,avgJm,avgPeakW,avgPeak100W,routeHits,jointHits,regretJ'];
const mean=vs=>vs.reduce((s,v)=>s+v,0)/vs.length,round=v=>+v.toFixed(5);
const arm=p=>p.edges.map(e=>e.action).join('+')||'ground';
const seen=new Set(train.map(r=>[r.x,r.y].join()));
for(const split of (process.argv.includes('--dev')?['test','challenge']:['test','challenge','audit'])){
  const rows=data(split),summary=results[split]={};
  const groups=split==='audit'?18:12;
  assert.equal(rows.length,groups*8);
  const runs=Object.fromEntries(Object.keys(models).map(k=>[k,[]]));
  for(let g=0;g<groups;g++){
    const id=split+'-'+String(g).padStart(2,'0');
    const opts=rows.filter(r=>r.name.startsWith(id+'-'));
    assert.equal(opts.length,8);
    const {x,y,dt,map}=opts[0];
    assert.ok(!seen.has([x,y].join()));
    assert.ok(opts.every(r=>r.map===map&&r.dt===dt&&r.x===x&&r.y===y&&r.meters.length===13&&
      r.meters.every(m=>m[4]===0&&m[0]>0&&m[1]>=m[2])));
    const boxes=base.boxes.concat(cfg.navChallenges.nav_hub[map].filter(o=>o.kind!=='temporary'));
    const planner=makePlanner(boxes,floorBounds(base),base.surfaces);
    const plan=(mode,model,period=dt,stops=0)=>planLinks(planner,boxes.filter(b=>b.kind==='hurdle'),
      start,{x,y},'eco','astar',new Set(),{mode,period,stops,model});
    const live=plan('robust'),classic=plan('energy');
    assert.equal(live.routes.length,4);
    if(!g){
      for(const [period,stops] of [[20,0],[80,0],[dt,3]]){
        const fallback=plan('robust',undefined,period,stops).selected;
        assert.ok(!fallback.pred.p0&&!fallback.profile);
        assert.equal(arm(fallback),arm(plan('energy',undefined,period,stops).selected));
      }
    }
    for(const p of live.routes){
      const pair=opts.filter(r=>r.choice===arm(p));
      assert.equal(pair.length,2);
      for(const r of pair){
        assert.deepEqual(r.profile,p0Policy.profiles[+r.name.at(-1)]);
        const f=energyFeatures(p,dt,0);
        assert.ok(f.path.every((v,i)=>Math.abs(v-r.features.path[i])<1e-5));
      }
    }
    const valid=opts.filter(r=>r.completed);
    const best=opts[0].meters.slice(1).map((_,i)=>Math.min(...valid.map(r=>r.meters[i+1][0])));
    for(const [label,model] of Object.entries(models)){
      const p=(label==='previous'?classic:label==='robust'?live:plan(label==='peak'?'peak':'robust',model)).selected;
      if(label==='randomBattery'){
        const deployed=plan('mean').selected;
        assert.equal(arm(deployed),arm(p));
        assert.deepEqual(deployed.profile,p.profile);
      }
      const action=arm(p),profile=p.profile?1:0;
      const r=opts.find(v=>v.choice===action&&+v.name.at(-1)===profile);
      assert.ok(r&&Number.isFinite(p.score));
      const log={success:r.success,completed:r.completed,seconds:r.seconds,distance:r.distance,
        supported:!!p.pred.p0,profile,action,motors:[]};
      runs[label].push(log);
      const same=valid.filter(v=>v.choice===action);
      for(const [i,[J,peak,peak100]] of r.meters.slice(1).entries()){
        const hit=r.completed&&same.some(v=>v.meters[i+1][0]===best[i]);
        const joint=r.completed&&J===best[i];
        log.motors.push({J,Jm:J/r.distance,peak,peak100,hit:+hit,joint:+joint,regret:J-best[i]});
      }
      const avg=k=>round(mean(log.motors.map(m=>m[k])));
      cases.push([split,g,map,dt,x,y,label,action,profile,+r.success,r.seconds,r.distance,
        avg('J'),avg('Jm'),avg('peak'),avg('peak100'),log.motors.filter(m=>m.hit).length,
        log.motors.filter(m=>m.joint).length,avg('regret')].join(','));
    }
  }
  for(const [label,rs] of Object.entries(runs)){
    const all=rs.flatMap(r=>r.motors);
    const finished=rs.filter(r=>r.completed);
    const ok=finished.flatMap(r=>r.motors);
    const avg=k=>round(mean(ok.map(m=>m[k])));
    const count=k=>all.filter(m=>m[k]).length;
    summary[label]={groups:rs.length,arrived:rs.filter(r=>r.success).length,completed:finished.length,
      applied:rs.filter(r=>r.supported).length,continuous:rs.filter(r=>r.profile).length,
      predictions:all.length,routeHits:count('hit'),jointHits:count('joint'),avgJ:avg('J'),avgJm:avg('Jm'),
      avgPeakW:avg('peak'),avgPeak100W:avg('peak100'),regretJ:avg('regret'),
      avgDistance:round(mean(finished.map(r=>r.distance))),avgSeconds:round(mean(finished.map(r=>r.seconds)))};
  }
  console.log(split);console.table(summary);
  for(const r of rows)seen.add([r.x,r.y].join());
}
for(const [name,text] of [['evaluation.json',JSON.stringify(results,null,2)+'\n'],['selection.csv',cases.join('\n')+'\n']]){
  if(process.argv.includes('--dev'))continue;
  if(process.argv.includes('--write'))writeFileSync(root+name,text);
  else assert.equal(readFileSync(root+name,'utf8'),text);
}
