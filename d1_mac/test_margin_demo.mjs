// Replay every archived braking failure through the same driving API as the page.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]);
const local=name=>readFileSync(resolve(dir,name));
const {drive,config}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')));
const original=globalThis.fetch;
let trials;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(local('controller.json'));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected '+url);
  };
  trials=(await config()).stairTrials;
}finally{globalThis.fetch=original}
const reference=JSON.parse(readFileSync(new URL('./results/grip_margin_web/paired.json',import.meta.url)));
let ms=0,count=0;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
const round=v=>Math.round(v*1e4)/1e4;
for(const stairRamp of Object.keys(trials)){
  if(!['RC81','RF39','RF77'].includes(stairRamp))continue;
  const row=reference[{RB:'braking',RC:'confirm',RJ:'jointFresh',RF:'reserveFresh'}[stairRamp.slice(0,2)]].rows[Number(stairRamp.slice(2))];
  assert.equal(row.axle.passed,false);
  for(const stairPolicy of ['axle','margin']){
    const cmd={course:'stairs_80',speed:.55,stairRamp,stairPolicy};
    let p=await drive({...cmd,reset:true});
    assert.equal(p.t,0);
    while(!p.stairs.complete&&p.status!=='fallen'&&p.t<45){
      ms+=20;
      p=await drive(cmd);
    }
    const s=p.stairs, r=row[stairPolicy];
    assert.deepEqual([s.complete,s.steps.filter(n=>n===2).length,round(s.impulse),round(s.peak),Math.round(p.t/.02)],
      [r.passed,r.active,r.upwardNs,r.peak,r.ticks],JSON.stringify(cmd));
    assert.deepEqual([round(s.rmse),round(s.loadTV)],[r.rmse,r.loadTV],stairPolicy+' '+stairRamp);
    assert.deepEqual([s.frontCapMs,s.rearCapMs],[r.frontCapMs,r.rearCapMs],stairPolicy+' '+stairRamp);
    assert.deepEqual([s.frontNegMs,s.rearNegMs],[r.frontNegMs,r.rearNegMs],stairPolicy+' '+stairRamp);
    assert.ok(Number.isFinite(s.trackingError)&&s.peakError>=Math.abs(s.trackingError));
    if(stairPolicy==='margin'){
      assert.ok(Number.isFinite(s.handoff)&&Math.abs(s.handoff)<=1);
      assert.ok(Number.isFinite(s.reserveWheel)&&s.reserveWheel>=0);
    }
    count++;
  }
}
assert.equal(count,6);
console.log('PASS',count,'archived braking replays');
