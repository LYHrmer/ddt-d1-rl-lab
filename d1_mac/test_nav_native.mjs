// From repo root: node d1_mac/test_nav_native.mjs [--method=qlearn|sarsa]
// Hub: node d1_mac/test_nav_native.mjs --hub [--rl-only] [--novel|--floors]
// Optional NAV_SEED=42 replaces the repeating jitter pattern with seeded delays.
// One continuous four-stop trip per schedule, in simulated time.
import {auditHub} from './test_nav_hub.mjs';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {createInterface} from 'node:readline';
import {PointNavigator} from './nav_control.js';
import {makePlanner} from './nav_planner.js';

if(process.argv.includes('--rl-only')||process.argv.includes('--novel'))
  assert.ok(process.argv.includes('--hub'),'Use --hub with --rl-only or --novel');

// Exercise the real native command, integration and snapshot paths. The Python
// side has no goal or waypoints. It holds each command for N control ticks.
const bridge = `
import json, sys
from d1_mac.drive_server import Session, DT
fields = 'x y t pitch yaw gyro_z speed lateral_speed status'.split()
for line in sys.stdin:
    req = json.loads(line)
    if req.get('reset'):
        s = Session(req.get('course','nav'))
    else:
        s.command(req['cmd'], s.p.tick*DT)
        for _ in range(req['ticks']):
            s.step(s.p.tick*DT)
    state = s.snapshot()
    packet = {k:state[k] for k in fields}
    if req.get('reset'):
        packet.update({k:state[k] for k in ('boxes','width','profile','surfaces')})
    print(json.dumps(packet, allow_nan=False))
`;
const python=process.env.PYTHON||'.venv_mac/bin/python';
const seed=Number(process.env.NAV_SEED??0);
assert.ok(Number.isInteger(seed)&&seed>=0&&seed<2**32,'NAV_SEED must be a uint32');
let rng=seed;
function jitter(i){
  if(process.env.NAV_SEED===undefined)return [1,2,4,3,5][i%5];
  rng=(Math.imul(1664525,rng)+1013904223)>>>0;
  return 1+Math.floor(5*rng/2**32);
}
const child=spawn(python,['-u','-c',bridge],{stdio:['pipe','pipe','inherit']});
await once(child,'spawn');
const exit=once(child,'exit');
const packets=createInterface({input:child.stdout})[Symbol.asyncIterator]();
async function exchange(message){
  child.stdin.write(JSON.stringify(message)+'\n');
  const row=await packets.next();
  assert.ok(!row.done,'Native Session exited before returning a packet');
  return JSON.parse(row.value);
}

async function trip(schedule,delay){
  let r=await exchange({reset:true});
  const {boxes}=r;
  const planner=makePlanner(boxes);
  const nav=new PointNavigator(planner,process.argv.find(s=>s.startsWith('--method='))?.slice(9));
  const errors=[],times=[];
  let clearance=Infinity;
  for(const [x,y] of [[16,0],[16.5,4.5],[12,-4.8],[0,0]]){
    const start=r.t, label=`${schedule} → (${x}, ${y})`;
    assert.ok(nav.select(r,{x,y}),label);
    for(let i=0;nav.active;i++){
      assert.ok(r.t-start<50,`${label} timeout`);
      assert.ok(!['collision','fallen','finish'].includes(r.status),`${label} ${r.status}`);
      for(const b of boxes){
        const dx=Math.max(0,Math.abs(r.x-b.x)-b.hx);
        const dy=Math.max(0,Math.abs(r.y-b.y)-b.hy);
        clearance=Math.min(clearance,Math.hypot(dx,dy));
      }
      const cmd=nav.step(r);
      if(nav.active)r=await exchange({cmd,ticks:delay(i)});
    }
    assert.equal(nav.state,'arrived',label);
    const error=Math.hypot(r.x-x,r.y-y);
    assert.ok(error<=.15&&Math.hypot(r.speed,r.lateral_speed)<.045&&Math.abs(r.gyro_z)<.09,label);
    errors.push((100*error).toFixed(1));
    times.push((r.t-start).toFixed(2));
  }
  assert.ok(clearance>planner.radius,`${schedule} crossed the inflated obstacle boundary`);
  console.log(`${schedule} 4/4 | error (cm) ${errors.join(', ')} | duration (s) ${times.join(', ')} | min sampled centre clearance ${clearance.toFixed(3)} m`);
}

try{
  if(process.argv.includes('--hub')){
    await auditHub(()=>exchange({reset:true,course:'nav_hub'}),cmd=>exchange({cmd,ticks:3}));
  }else{
    await trip('40 ms',()=>2);
    await trip(process.env.NAV_SEED===undefined?'20/40/80/60/100 ms':`20–100 ms seed ${seed}`,jitter);
    await trip('80 ms',()=>4);
  }
}finally{
  child.stdin.end();
  const [code]=await exit;
  assert.equal(code,0);
}
