// node d1_mac/test_nav_carts.mjs SITE — native/WASM trajectory, sensor and contact parity.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const site=resolve(process.argv[2]||'.mac-cache/site');
const {config,drive}=await import(pathToFileURL(resolve(site,'drive_adapter.js')).href);
const fetch=globalThis.fetch;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(readFileSync(resolve(site,'controller.json')));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected asset '+url);
  };
  await config();
}finally{globalThis.fetch=fetch}

// The first five trials intentionally run into the cart. The sixth only
// nudges forward, then yields through the midpoint dwell and lane reversal.
const trials=['cross','oncoming','pause','traffic','random','pause'].map((challenge,i)=>{
  const motionSeed=i<5?42:65537,count=i<5?230:560;
  return [{reset:true,challenge,motionSeed},{speed:0},...Array.from({length:count},(_,j)=>
    ({speed:i<5?.8:j<4?.25:0,paused:j>=8&&j<13,stop:j===28&&i===5}))];
});
trials.push([trials[0][0]],[{reset:true}]);
for(const motionSeed of [0,1,2,3,4,5,6,7,999999])
  trials.push([{reset:true,challenge:'random',motionSeed},{speed:0},{paused:true}]);
const rows=JSON.parse(execFileSync(process.env.PYTHON||'.venv_mac/bin/python',['-c',`
import json,sys
from d1_mac.drive_server import Session,DT
from d1_mac.nav_carts import generate
for seed in [True,-1,.25,1000000]:
    try: generate('cross',seed)
    except ValueError: continue
    raise AssertionError(seed)
rows=[]
for commands in json.load(sys.stdin):
    for packet in commands:
        if packet.get('reset'):
            s=Session('nav_hub',challenge=packet.get('challenge','off'),motion_seed=packet.get('motionSeed',42))
        else:
            s.command(packet,s.p.tick*DT)
            s.step(s.p.tick*DT)
        r=s.snapshot()
        for i,c in enumerate(r['movers']):
            assert list(s.p.d.geom('barrier_cart_'+str(i)).xpos)==[c['x'],c['y'],c['z']]
        rows.append([r[k] for k in ('motionTime','motionKind','motionSeed','movers','navDepth','status','t','navDepthTime','navDepthPose')])
print(json.dumps(rows,allow_nan=False))
`],{input:JSON.stringify(trials),maxBuffer:4e6}));
const original=Object.getOwnPropertyDescriptor(performance,'now');
let ms=0,n=0;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
try{
  for(const motionSeed of [true,-1,.25,1000000])
    await assert.rejects(drive({course:'nav_hub',reset:true,challenge:'cross',motionSeed}));
  const pose=r=>[r.x,r.y,r.yaw,r.t,r.navDepth,r.navDepthTime,r.navDepthPose,r.movers];
  const modes=new Set();
  let start,oncomingDepth;
  for(const [index,commands] of trials.entries()){
    let prev,r,dwell=0,reversed=false;
    for(const [i,cmd] of commands.entries()){
      ms+=20;
      r=await drive({course:'nav_hub',...cmd});
      const [time,kind,seed,carts,depth,status,t,stamp,exposure]=rows[n++];
      assert.deepEqual([r.motionTime,r.motionKind,r.motionSeed,r.movers],[time,kind,seed,carts]);
      assert.equal(r.status,status);
      assert.ok(Math.abs(r.t-t)<1e-8&&Math.abs(t-time)<1e-8);
      assert.ok(Math.abs(r.navDepthTime-stamp)<1e-8);
      for(let j=0;j<3;j++)assert.ok(Math.abs(r.navDepthPose[j]-exposure[j])<1e-6);
      if(cmd.challenge==='random')modes.add(kind);
      assert.deepEqual(r.navDepth,depth);
      assert.ok(r.boxes.every(b=>b.kind!=='cart'));
      carts.forEach(({x,y,z},j)=>assert.deepEqual(r.bodies['cart_'+j].pos,[x,y,z]));
      if(i<=1){
        assert.equal(time,0);
        assert.equal(stamp,0);
        if(i)assert.deepEqual(pose(r),pose(prev));
      }
      if(cmd.paused||prev?.status==='collision')assert.deepEqual(pose(r),pose(prev));
      if(i>=2&&!cmd.paused&&prev.status!=='collision'){
        assert.ok(Math.abs(time-prev.motionTime-.02)<1e-8,'cart clock did not advance');
        if(cmd.stop)assert.notDeepEqual(r.movers,prev.movers);
      }
      if(index===0&&!i)start=pose(r);
      if(index===1&&!i)oncomingDepth=r.navDepth;
      if(index===5&&i>31){
        if(carts[0].y===0&&carts[0].vy===0)dwell++;
        if(carts[0].direction!==prev.movers[0].direction)reversed=true;
      }
      prev=r;
    }
    if(index<5)assert.equal(r.status,'collision');
    if(index===5)assert.ok(dwell>=49&&reversed&&r.status==='stopped');
    if(index===6)assert.deepEqual(pose(r),start);
    if(index===7){
      assert.deepEqual(r.movers,[]);
      assert.ok(oncomingDepth.some((d,k)=>d<r.navDepth[k]-.1),'camera missed approaching cart');
    }
  }
  assert.deepEqual(modes,new Set(['cross','pause','oncoming','traffic']));
}finally{
  if(original)Object.defineProperty(performance,'now',original);
  else delete performance.now;
}
console.log('PASS',n,'native/WASM cart poses and depth, yield, pause, collision, replay, reset');
