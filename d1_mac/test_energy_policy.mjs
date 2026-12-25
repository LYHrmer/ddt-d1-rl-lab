// Frozen-arm evaluation. The trainer never consumes any of these targets.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {makePlanner,floorBounds} from './nav_planner.js';
import {planLinks} from './nav_links.js';
import {predictDriveEnergy,refineDriveEnergy,scoreDriveEnergy} from './nav_energy.js';

const [site,source]=process.argv.slice(2),dir='d1_mac/results/nav_energy/';
const lines=name=>readFileSync(name,'utf8').trim().split('\n').map(JSON.parse);
const params=JSON.parse(readFileSync(dir+'training.json','utf8'));
const config=JSON.parse(readFileSync(resolve(site,'controller.json'),'utf8'));
const base=config.courses.find(c=>c.id==='nav_hub');
const trained=new Set(lines(dir+'train.jsonl').map(r=>[r.x,r.y].join()));
const groups=new Map(),result={},raw=[];
const round=x=>+x.toFixed(5);
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const option=p=>p.edges.map(e=>e.action).join('+')||'ground';
for(const split of ['ref','blind','shift','grip','final','audit']){
  const data=lines(source?resolve(source,split+'.jsonl'):dir+'test.jsonl').filter(r=>source||r.split===split);
  assert.equal(data.length,{ref:48,blind:96,shift:24,grip:32,final:96,audit:40}[split]);
  const rows=[];
  for(const r of data){
    assert.ok(!trained.has([r.x,r.y].join())&&r.completed&&r.holds===r.stops);
    raw.push({...r,split});
    const p=predictDriveEnergy(r.features);
    const [a,b]=r.legs[0],heading=Math.atan2(b.y-a.y,b.x-a.x)-r.yaw0;
    const revised=r.prefix?refineDriveEnergy(p,r.dt,heading,r.prefix.distance,r.prefix.slipM):null;
    if(split==='grip'||split==='audit')assert.ok(revised);
    const e=r.energy,w=r.previous.joules,[kw,kt,c]=params.affine;
    const sum=k=>Object.values(r.phases).reduce((s,v)=>s+v[k],0);
    assert.ok(Math.abs(sum('electricJ')-e.electricJ)<1e-5);
    assert.ok(Math.abs(sum('slipM')-e.slipM)<1e-5);
    rows.push({pair:[r.map,r.x,r.y,r.dt,r.choice].join(),dt:r.dt,choice:r.choice,mu:r.mu,stops:r.stops,turn:r.turn,
      wheel:e.wheelJ,leg:e.legJ,seconds:r.seconds,contact:e.slipJ,
      target:e.electricJ,old:w*params.ratio,affine:kw*w+kt*r.previous.seconds+c,initial:p.electricJ,
      forecast:revised?.electricJ??p.electricJ,slip:e.slipM,slip0:p.slipM,slip1:revised?.slipM??p.slipM,
      work:r.joules,oldWork:w,positive:p.positiveJ,supported:p.energySupported});
    if(['ref','blind','final'].includes(split)){
      const id=[split,r.x,r.y,r.map,r.dt].join();
      if(!groups.has(id))groups.set(id,new Map());
      groups.get(id).set(r.choice,r);
    }
  }
  function metrics(xs){
    const mae=(k,truth='target')=>round(mean(xs.map(x=>Math.abs(x[k]-x[truth]))));
    return {n:xs.length,supported:xs.filter(x=>x.supported).length,
      ratioMAE:mae('old'),affineMAE:mae('affine'),departureMAE:mae('initial'),updatedMAE:mae('forecast'),
      slipMAE:mae('slip0','slip'),updatedSlipMAE:mae('slip1','slip'),
      previousWorkMAE:mae('oldWork','work'),workMAE:mae('positive','work')};
  }
  result[split]=metrics(rows);
  if(split==='final'){
    result.turns=metrics(rows.filter(r=>r.turn>=10));
    result.fewTurns=metrics(rows.filter(r=>r.turn<10));
  }
  if(split==='grip'){
    result.reducedFriction=metrics(rows.filter(r=>r.mu!==null));
    result.serviceStops=metrics(rows.filter(r=>r.stops));
    result.dryStops=metrics(rows.filter(r=>r.stops&&!r.mu));
  }
  if(split==='grip'||split==='audit'){
    // Estimate excess energy on matched routes, not merely the total on
    // different routes. Hold the destination, arm and command period fixed.
    const dry=new Map(rows.filter(r=>!r.stops&&!r.mu).map(r=>[r.pair,r]));
    assert.equal(dry.size,8);
    const paired=split==='grip'?'paired':'auditPaired';
    result[paired]={};
    const settings=split==='grip'?[['stops',null,3],['slip',.70,0],['combined',.59,3]]:
      [['strong',.58,0],['medium',.68,0],['light',.76,0],['combined',.68,3]];
    if(split==='audit')result.auditSlip=metrics(rows.filter(r=>r.mu&&!r.stops));
    for(const [name,mu,stops] of settings){
      const xs=rows.filter(r=>r.stops===stops&&r.mu===mu);
      assert.deepEqual(new Set(xs.map(r=>r.pair)),new Set(dry.keys()));
      assert.equal(xs.length,dry.size);
      const diff=(r,k)=>r[k]-dry.get(r.pair)[k];
      const avg=k=>round(mean(xs.map(r=>diff(r,k))));
      const error=k=>round(mean(xs.map(r=>Math.abs(diff(r,k)-diff(r,'target')))));
      result[paired][name]={n:xs.length,increases:xs.filter(r=>diff(r,'target')>0).length,
        deltaJ:avg('target'),wheelJ:avg('wheel'),legJ:avg('leg'),mechanicalJ:avg('work'),
        slipM:avg('slip'),contactJ:avg('contact'),seconds:avg('seconds'),
        affineDeltaMAE:error('affine'),departureDeltaMAE:error('initial'),updatedDeltaMAE:error('forecast')};
    }
  }
}
const decisions=[];
for(const [id,options] of [...groups].sort()){
  const {map,dt,x,y,legs,yaw0}=options.get('ground');
  const start={...legs[0][0],yaw:yaw0*180/Math.PI};
  const boxes=base.boxes.concat(config.navChallenges.nav_hub[map].filter(o=>o.kind!=='temporary'));
  const planner=makePlanner(boxes,floorBounds(base),base.surfaces);
  const rails=boxes.filter(o=>o.kind==='hurdle');
  const plan=mode=>planLinks(planner,rails,start,{x,y},'eco','astar',new Set(),{mode,period:dt});
  const prev=option(plan('learned').selected);
  const {routes,selected}=plan('energy');
  assert.deepEqual(routes.map(option).sort(),[...options.keys()].sort());
  const newArm=option(selected);
  for(const p of routes){
    const r=options.get(option(p));
    assert.ok(Math.abs(r.route.length-p.length)<1e-5);
    assert.ok(Math.abs(p.pred.electricJ-predictDriveEnergy(r.features).electricJ)<1e-4);
  }
  const actual=k=>options.get(k).energy.electricJ;
  const best=Math.min(...[...options.keys()].map(actual));
  decisions.push({id,prev,newArm,priorJ:actual(prev),newJ:actual(newArm),best});
  if(dt===60&&map==='linkHub'&&x===15.5){
    // Mixed support must keep every score in mechanical joules.
    routes[0].legs[0].floor=10000;
    for(const p of routes)p.score=p.joules;
    scoreDriveEnergy(routes,'eco',dt);
    assert.equal(routes[0].pred.energySupported,false);
    assert.ok(routes.every(p=>p.score===p.joules));
  }
}
for(const split of ['ref','blind','final']){
  const xs=decisions.filter(d=>d.id.startsWith(split));
  const summary=k=>({optimal:xs.filter(d=>d[k]===d.best).length,
    regretJ:round(mean(xs.map(d=>d[k]-d.best)))});
  result[split].ranking={n:xs.length,previous:summary('priorJ'),energy:summary('newJ')};
}
if(source){
  raw.sort((a,b)=>[a.split,a.map,a.dt,a.choice,a.x,a.stops,a.mu].join().localeCompare(
    [b.split,b.map,b.dt,b.choice,b.x,b.stops,b.mu].join()));
  writeFileSync(dir+'test.jsonl',raw.map(x=>JSON.stringify(x)).join('\n')+'\n');
  writeFileSync(dir+'validation.json',JSON.stringify(result,null,2)+'\n');
  writeFileSync(dir+'ranking.csv','split,x,y,map,dt,previous,energy,previousJ,energyJ,minimumJ\n'+decisions.map(
    d=>[d.id,d.prev,d.newArm,...[d.priorJ,d.newJ,d.best].map(round)].join(',')).join('\n')+'\n');
}else assert.deepEqual(result,JSON.parse(readFileSync(dir+'validation.json','utf8')));
console.log(JSON.stringify(result));
