// Optional comparison in the existing WASM world evaluators. None of these
// diagnostics is an observation or a command supplied to Navigator.
import assert from 'node:assert/strict';

export const policy=process.argv.find(x=>x.startsWith('--policy='))?.slice(9);

export function configure(weights,which=policy){
  assert.ok(['Delta','Sense'].includes(which));
  assert.ok(weights.gripDelta);
  if(which==='Sense')assert.ok(weights.gripSense);
  return {...weights,deltaEnabled:true,senseEnabled:which==='Sense'};
}

export function auditDriver(nav,which=policy){
  assert.equal(nav.grip?.constructor.name,'Delta');
  if(which==='Delta'){
    assert.ok(!nav.sense);
    return {};
  }
  assert.equal(which,'Sense');
  const {counts,force}=nav.sense;
  assert.equal(force.length,4);
  assert.ok(force.every(Number.isFinite));
  assert.ok(Object.values(counts).some(n=>n>0),'Sense never ran');
  return {senseCounts:{...counts}};
}
