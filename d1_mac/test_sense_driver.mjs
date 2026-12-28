// Optional comparison in the existing WASM world evaluators. None of these
// diagnostics is an observation or a command supplied to Navigator.
import assert from 'node:assert/strict';

export const policy=process.argv.find(x=>x.startsWith('--policy='))?.slice(9);

export function configure(weights,which=policy){
  assert.ok(['Delta','Sense','Orbit','Arc'].includes(which));
  assert.ok(weights.gripDelta);
  if(which!=='Delta')assert.ok(weights.gripSense);
  if(['Orbit','Arc'].includes(which))assert.ok(weights.orbit);
  return {...weights,arcEnabled:which==='Arc',deltaEnabled:true,senseEnabled:which!=='Delta',orbitEnabled:['Orbit','Arc'].includes(which)};
}

export function auditDriver(nav,which=policy){
  assert.equal(nav.grip?.constructor.name,'Delta');
  if(which==='Delta'){
    assert.ok(!nav.sense);
    return {};
  }
  assert.ok(['Orbit','Sense','Arc'].includes(which));
  assert.equal(!!nav.orbit,['Orbit','Arc'].includes(which));
  if(which==='Arc')assert.equal(nav.orbit.arc.version,'arc-1');
  const {counts,force}=nav.sense;
  assert.equal(force.length,4);
  assert.ok(force.every(Number.isFinite));
  assert.ok(Object.values(counts).some(n=>n>0),'Sense never ran');
  return {senseCounts:{...counts}};
}
