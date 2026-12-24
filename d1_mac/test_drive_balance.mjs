// Worker for web_balance.py. The earlier Recovery policy is replayed with an
// identical camera, motor limits, geometry, command and contact audit.
import assert from 'node:assert/strict';
import {createInterface} from 'node:readline';
import {params,layouts,simulate} from './test_drive_recovery.mjs';

for await(const line of createInterface({input:process.stdin})){
  const {ids,parameters}=JSON.parse(line);
  if(parameters){
    const policy={version:'D1-summit-web-v1',parameters};
    console.log(JSON.stringify(ids.map(id=>simulate(id,params.recovery,true,policy))));
    continue;
  }
  const rows=ids.map(id=>{
    if(id==='fusion_trail'||id==='fusion_ridge'){
      const course=params.courses.find(c=>c.id===id);
      for(const k of ['width','profile','goal','boxes','segments'])
        assert.deepEqual(layouts[id][k],course[k],id+' '+k);
    }
    const before=simulate(id,params.recovery,false,null);
    const after=simulate(id,params.recovery,false,params.summit);
    assert.deepEqual(before.boxCenterMps,after.boxCenterMps);
    if(!after.adjusted)assert.deepEqual(after,before);
    if(/-[567]$/.test(id))assert.equal(after.adjusted,false,id);
    return {id,before,after};
  });
  console.log(JSON.stringify(rows,(_,v)=>typeof v==='number'?+v.toFixed(6):v));
}
