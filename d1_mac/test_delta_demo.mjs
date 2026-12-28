// Replay the new AD braking presets through the same driving API as the page.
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
const reference=JSON.parse(readFileSync(new URL('./results/grip_delta_web/paired.json',import.meta.url)));
let ms=0,count=0;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
const round=v=>Math.round(v*1e4)/1e4;
for(const stairRamp of Object.keys(trials)){
  if(!/^AD[0-9]+$/.test(stairRamp))continue;
  const row=reference.rows[128+Number(stairRamp.slice(2))];
  for(const stairPolicy of ['chain','delta']){
    const cmd={course:'stairs_80',speed:.55,stairRamp,stairPolicy};
    let p=await drive({...cmd,reset:true});
    assert.equal(p.t,0);
    let samples=0;
    while(!p.stairs.complete&&p.status!=='fallen'&&p.t<45){
      ms+=20;
      p=await drive(cmd);
      const g=p.recoveryControl;
      if(g.deciding){
        assert.ok(g.values.length===3&&g.values.every(v=>Number.isFinite(v)&&Math.abs(v)<=1));
        assert.equal(g.allocation,['原分配','偏前轴','偏后轴'][g.choice[1]]);
        assert.ok(Number.isFinite(g.lag));
        assert.ok(g.horizons.length===3&&g.horizons.every(v=>Number.isFinite(v)&&Math.abs(v)<=2));
        assert.ok(g.blendWeights.length===3&&g.blendWeights.every(w=>Number.isFinite(w)&&w>0));
        assert.ok(Math.abs(g.blendWeights.reduce((a,b)=>a+b,0)-1)<1e-9);
        assert.ok(g.tractionValues.length===2&&g.tractionValues.every(Number.isFinite));
        if(stairPolicy==='delta'){
          assert.ok(g.chainAction>=0&&g.chainAction<=4&&Number.isFinite(g.chainValue));
          assert.ok(Number.isFinite(g.frontPrediction)&&g.frontPrediction>=0);
          assert.ok(g.slot>=0&&g.slot<=2&&g.forecast===null);
          assert.ok(Number.isFinite(g.tractionStd)&&g.tractionStd>0);
          assert.deepEqual(g.deltaAction,[...g.ratePair,...g.torquePair]);
          assert.ok(g.ratePair.length===2&&g.ratePair.every(v=>Number.isFinite(v)&&Math.abs(v)<=1));
          assert.ok(g.torquePair.length===2&&g.torquePair.every(v=>Number.isFinite(v)&&Math.abs(v)<=.35));
        }else{
          assert.equal(g.deltaAction,undefined);
          assert.ok(Number.isFinite(g.forecast));
        }
        samples++;
      }
    }
    const s=p.stairs, r=row[stairPolicy];
    assert.deepEqual([s.complete,s.steps.filter(n=>n===2).length,round(s.impulse),round(s.peak),Math.round(p.t/.02)],
      [r.passed,r.active,r.upwardNs,r.peak,r.ticks],JSON.stringify(cmd));
    assert.deepEqual([round(s.rmse),round(s.loadTV)],[r.rmse,r.loadTV],stairPolicy+' '+stairRamp);
    assert.deepEqual([s.frontCapMs,s.rearCapMs],[r.frontCapMs,r.rearCapMs],stairPolicy+' '+stairRamp);
    assert.deepEqual([s.frontNegMs,s.rearNegMs],[r.frontNegMs,r.rearNegMs],stairPolicy+' '+stairRamp);
    assert.ok(Number.isFinite(s.trackingError)&&s.peakError>=Math.abs(s.trackingError));
    assert.ok(s.tractionN.length===2&&s.tractionN.every(Number.isFinite));
    assert.deepEqual(s.positiveNs.map(round),r.traction.slice(0,2).map(round));
    assert.ok(samples>0);
    assert.equal(p.recoveryControl.effect,undefined);
    {
      const c=p.recoveryControl;
      assert.ok(c.ready>=0&&c.ready<=1&&c.capacity>=0&&c.capacity<=1);
      for(const k of ['entries','exits','reentries','forced'])assert.equal(c[k],r.recovery[k],k+' '+stairRamp);
      assert.ok(s.phaseRisk>=0&&s.phaseRisk<=1);
      assert.equal(s.contactPhase.length,2);
      assert.ok(s.contactPhase.every(v=>v>=0&&v<=1));
      assert.ok(Number.isFinite(s.handoff)&&Math.abs(s.handoff)<=1);
      assert.ok(Number.isFinite(s.reserveWheel)&&s.reserveWheel>=0);
    }
    count++;
  }
}
assert.equal(count,8);
console.log('PASS',count,'continuous drive trial replays');
