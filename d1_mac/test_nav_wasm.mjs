// node d1_mac/test_nav_wasm.mjs SITE [--stress] [--method=qlearn|sarsa]
// node d1_mac/test_nav_wasm.mjs SITE --hub [--rl-only] [--novel|--floors]
// Browser clock and fetch are local substitutes. Drive real MuJoCo WASM.
import {auditHub} from './test_nav_hub.mjs';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {PointNavigator} from './nav_control.js';
import {makePlanner} from './nav_planner.js';
import {navDestinations,navPoint} from './nav_map.js';

if(process.argv.includes('--rl-only')||process.argv.includes('--novel'))
  assert.ok(process.argv.includes('--hub'),'Use --hub with --rl-only or --novel');

const dir=resolve(process.argv[2]||'.mac-cache/site');
const {drive,config}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')).href);
const request=globalThis.fetch;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(readFileSync(resolve(dir,'controller.json')));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected asset '+url);
  };
  await config();
}finally{globalThis.fetch=request}

let ms=0;
const go=(cmd,dt=40)=>{ms+=dt;return drive({course:'nav',...cmd})};
const canvas={getBoundingClientRect:()=>({left:12,top:100,width:440,height:280})};
assert.deepEqual(navPoint(canvas,{clientX:72,clientY:240}),navDestinations.home);
assert.deepEqual(navPoint(canvas,{changedTouches:[{clientX:392,clientY:240}]}),navDestinations.A);
const originalNow=Object.getOwnPropertyDescriptor(performance,'now');
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});

let r,nav;
async function reset(){
  r=await go({reset:true});
  nav=new PointNavigator(makePlanner(r.boxes),process.argv.find(s=>s.startsWith('--method='))?.slice(9));
  assert.equal(r.status,'ready');
}
async function trip(goal,interval){
  const start=r.t;
  assert.ok(nav.select(r,goal));
  let clearance=Infinity;
  while(nav.active){
    assert.ok(r.t-start<50,'Timeout');
    assert.ok(!['fallen','collision','finish'].includes(r.status),r.status);
    clearance=Math.min(clearance,nav.planner.clearance(r));
    const cmd=nav.step(r);
    r=await go(cmd,interval());
  }
  const error=Math.hypot(goal.x-r.x,goal.y-r.y);
  console.log(nav.state,goal.x.toFixed(3),goal.y.toFixed(3),'time',(r.t-start).toFixed(2),'error',error.toFixed(4),'clearance',clearance.toFixed(4));
  assert.equal(nav.state,'arrived');
  assert.ok(error<=.15&&Math.hypot(r.speed,r.lateral_speed)<.045&&Math.abs(r.gyro_z)<.09);
  assert.ok(clearance>nav.planner.radius);
}

try{
  if(process.argv.includes('--hub')){
    await auditHub(()=>go({course:'nav_hub',reset:true}),cmd=>go({course:'nav_hub',...cmd},60));
  }else if(process.argv.includes('--stress')){
    // Freeze each sampled target and cadence independently of how long
    // preceding legs now take. Entry 21 is the tangent pillar approach.
    const seeds=[
      21,691410231,3146934956,1718369533,1441679449,1960413622,2481310722,3927420582,
      911260836,3464981789,1647111799,839892169,814518361,2571975806,203922595,3771515004,
      502669359,557323498,1605077088,747630171,3336626878,3389863622,3980878836,2644329821,
      3625851409,1552344165,2662376607,3907679835,1733798437,3264998859,361607731,2780595731,
      704851913,674506958,2383173249,3438965645,3850066537,2948785656,2360613199,2251048776,
      2890655187,4002593269,2307468829,3149481479,1837712001,3935466170,1478080748,4131235449,
      2485510505,106606667,2687881126,3482896496,895841228,718164743,60316441,3625076864,
      1840738074,3577356010,3251984508,3966955299,1650103037,2247356279,1679038873,1643379102,
      107071679,3696328218,271447129,3413519285,
    ];
    await reset();
    for(let seed of seeds){
      const rand=()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32;
      await trip({x:-2.2+20.4*rand(),y:-6.2+12.4*rand()},()=>20*(1+Math.floor(4*rand())));
    }
  }else{
    for(const dt of [20,40,80]){
      await reset();
      for(const goal of Object.values(navDestinations))await trip(goal,()=>dt);
    }
  }
  if(!process.argv.includes('--rl-only')){
    await reset();
    assert.ok(nav.select(r,navDestinations.A));
    assert.ok(nav.path.length>2);
    for(let i=0;i<45;i++)r=await go(nav.step(r));
    assert.ok(r.x>0);
    assert.ok(nav.select(r,navDestinations.C));
    assert.deepEqual(nav.path[0],{x:r.x,y:r.y});
    assert.equal(nav.select(r,{x:5,y:0}),false);
    assert.equal(nav.state,'invalid');
    assert.equal(nav.goal,null);
    for(let i=0;i<25;i++)r=await go(nav.step(r));
    assert.equal(r.status,'stopped');
    assert.ok(Math.abs(r.speed)<.05);
    console.log('PASS navigation, replacement and cancellation');
  }
}finally{
  if(originalNow)Object.defineProperty(performance,'now',originalNow);
  else delete performance.now;
}
