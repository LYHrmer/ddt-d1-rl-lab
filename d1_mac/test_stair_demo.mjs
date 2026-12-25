// Compare public browser telemetry with the archived 500 Hz test observer.
// This goes through drive(), including warmup, surface changes and reset.
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const dir=resolve(process.argv[2]);
const file=n=>readFileSync(resolve(dir,n));
const {drive,config}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')));
const fetch=globalThis.fetch;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(file('controller.json'));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected asset '+url);
  };
  await config();
}finally{globalThis.fetch=fetch}
let ms=0;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
const record=JSON.parse(readFileSync(new URL('./results/grip_web/paired.json',import.meta.url)));
const current=JSON.parse(readFileSync(new URL('./results/grip_adaptive_web/paired.json',import.meta.url)));
const reference=[...current.surface.rows,...current.shifted.rows,...current.holdout.rows];
const inputs=[record.surface.rows.find(r=>r.mu===null&&r.speed===.5),
              ...[...record.shifted.rows,...record.holdout.rows].filter(r=>!r.current.passed)];
assert.equal(inputs.length,9);
const conditions=c=>c.mu===null?'slow':typeof c.mu==='number'?'slick':c.mu;
const run=async (c,stairPolicy)=>{
  const cmd={course:'stairs_80',speed:c.speed,stairGrip:conditions(c),stairPolicy};
  let p=await drive({...cmd,reset:true}),uncertainty=0;
  assert.deepEqual(p.stairs.steps,[0,0,0,0]);
  assert.equal(p.stairs.impulse,0);
  while(p.status!=='fallen'&&!p.stairs.complete&&p.t<45){
    ms+=20;
    p=await drive(cmd);
    if(stairPolicy==='adaptive'){
      assert.ok(Number.isFinite(p.slip.uncertainty)&&p.slip.uncertainty>=0);
      uncertainty=Math.max(uncertainty,p.slip.uncertainty);
    }
  }
  if(stairPolicy==='adaptive')assert.ok(uncertainty>0);
  const {steps,impulse,peak,complete}=p.stairs;
  const summary={stairPolicy,speed:c.speed,road:cmd.stairGrip,complete,
    active:steps.filter(x=>x===2).length,upwardNs:+impulse.toFixed(4),
    peak:+peak.toFixed(4),ticks:Math.round(p.t/.02)};
  console.log(JSON.stringify(summary));
  return summary;
};
for(const c of inputs){
  const adaptive=reference.find(r=>r.speed===c.speed&&r.mu===c.mu)?.adaptive;
  assert.ok(adaptive?.passed);
  for(const [name,ref] of [['load',c.current],['online',c.old],['adaptive',adaptive]]){
    const actual=await run(c,name);
    assert.equal(actual.complete,ref.passed);
    for(const key of ['ticks','active','upwardNs','peak'])
      assert.equal(actual[key],ref[key],name+' '+c.speed+' '+c.mu+' '+key);
  }
}
await assert.rejects(drive({course:'flat',stairPolicy:'adaptive'}));
await assert.rejects(drive({course:'stairs_80',stairPolicy:'unknown'}));
