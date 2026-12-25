// Verify all speed ramps through the actual public driving API. The training
// harness uses Navigator directly, so this also checks dispatch and UI clocks.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]);
const local=name=>readFileSync(resolve(dir,name));
const {drive,config,stairCommand}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')));
const original=globalThis.fetch;
let ramps;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(local('controller.json'));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected '+url);
  };
  ramps=(await config()).stairRamps;
}finally{globalThis.fetch=original}
const records=name=>JSON.parse(readFileSync(new URL('./results/'+name+'/paired.json',import.meta.url))).changes.rows;
const previous=records('grip_adaptive_web');
const current=records('grip_wide_web');
let ms=0;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
const trial={course:'stairs_80',speed:.55,stairGrip:'low',stairRamp:'brake',stairPolicy:'wide'};
const advance=async (cmd,n=1)=>{ms+=20*n;return drive(cmd)};
const round=v=>Math.round(v*1e4)/1e4;
let count=0;
for(const [stairRamp,[start,end]] of Object.entries(ramps)){
  assert.equal(stairCommand(stairRamp,179,0),0);
  assert.equal(stairCommand(stairRamp,120,-.38),-.38);
  for(const [stairGrip,mu] of [['low',.38],['smooth','smooth'],['patch','patch'],['normal',null]]){
    const match=c=>c.mu===mu&&c.speed===start&&c.end===end;
    const old=previous.find(match).adaptive, row=current.find(match);
    assert.equal(row.adaptive.passed,old.passed);
    for(const [stairPolicy,reference] of [['adaptive',old],['wide',row.wide]]){
      const cmd={...trial,stairPolicy,stairGrip,stairRamp};
      let p=await drive({...cmd,reset:true}),peak=0;
      assert.equal(p.stairs.impulse,0);
      assert.equal(p.t,0);
      while(!p.stairs.complete&&p.status!=='fallen'&&p.t<45){
        const ticks=Math.round(p.t/.02);
        p=await advance(cmd);
        const expected=start+(end-start)*Math.min(1,Math.max(0,(ticks*.02-3.)/1.3));
        if(p.status!=='fallen')assert.ok(Math.abs(p.target-expected)<1e-10);
        assert.ok(p.stairs.load.every(v=>Number.isFinite(v)&&v>=0));
        if(stairPolicy==='wide'){
          assert.ok(p.stairs.transfer>=0&&p.stairs.transfer<=1);
          peak=Math.max(p.stairs.transfer,peak);
        }else assert.equal(p.stairs.transfer,null);
      }
      if(stairPolicy==='wide'&&stairRamp==='brake'&&stairGrip==='low')assert.ok(peak>0);
      const s=p.stairs;
      assert.deepEqual([s.complete,s.steps.filter(n=>n===2).length,round(s.impulse),round(s.peak),Math.round(p.t/.02)],
        [reference.passed,reference.active,reference.upwardNs,reference.peak,reference.ticks],JSON.stringify(cmd));
      count++;
    }
  }
}
// Stop, pause, a changed ramp, and several simulation ticks per display frame.
let p=await drive({...trial,reset:true});
for(let i=0;i<46;i++)p=await advance(trial,4);
const t=p.t;
p=await advance({...trial,paused:true},4);
assert.equal(t,p.t);
p=await advance({...trial,stop:true});
assert.equal(p.target,0);
p=await advance({...trial,stairRamp:'nearby'});
assert.equal(p.t,0);
assert.equal(p.stairs.impulse,0);
await assert.rejects(drive({...trial,stairRamp:'__proto__'}));
await assert.rejects(drive({course:'flat',stairRamp:'brake'}));
assert.equal(count,24);
console.log('PASS',count,'stair trials and the stop, pause, invalid ramp and reset checks');
