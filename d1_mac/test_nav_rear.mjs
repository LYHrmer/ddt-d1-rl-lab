// node d1_mac/test_nav_rear.mjs SITE — independent rear scanner geometry and parity.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {peopleModes} from './nav_people.js';

const dir=resolve(process.argv[2]||'.mac-cache/site');
const {config,drive}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')).href);
const fetch=globalThis.fetch;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(readFileSync(resolve(dir,'controller.json')));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected asset '+url);
  };
  await config();
}finally{globalThis.fetch=fetch}

const trials=[['nav','off',56],['nav_hub','off',32],['nav_hub','oncoming',256],
  ...peopleModes.map(k=>['nav_hub',k,['peak','rear'].includes(k)?305:20])];
const commands=trials.map(([course,challenge,n])=>Array.from({length:n},(_,i)=>({
  course,challenge,motionSeed:42,reset:!i,paused:i>=12&&i<17,
  speed:i<=4?.25:0,yaw_rate:challenge==='oncoming'?.68:course==='nav'?.35:0
})));
const rows=JSON.parse(execFileSync(process.env.PYTHON||'.venv_mac/bin/python',['-c',`
import json,math,sys
import mujoco as mj
from d1_mac.drive_server import Session, DT, rear_ranges

keys=('rearDepth','rearDepthPose','rearDepthTime')
blind=Session('nav_hub',blind=True).snapshot()
assert all(blind[k] is None for k in keys)
# Change actual mocap positions without changing any actor metadata. The
# nearer cylinder should occlude the far one. No hits beyond the 3 m limit.
s=Session('nav_hub',challenge='walk')
p=s.p
yaw=math.atan2(p.d.xmat[p.b,3],p.d.xmat[p.b,0])
def place(i,angle,distance):
    a=yaw+math.radians(angle)
    p.d.mocap_pos[i]=[p.d.qpos[0]-.4*math.cos(yaw)+distance*math.cos(a),
                      p.d.qpos[1]-.4*math.sin(yaw)+distance*math.sin(a),.85]
def read():
    mj.mj_forward(p.m,p.d)
    return rear_ranges(p,yaw)
place(0,180,2.)
place(1,180,1.)
assert read()[16]==.78
place(1,100,1.5)
assert read()[16]==1.78 and read()[0]==1.28
place(0,260,1.5)
assert read()[32]==1.28
place(0,180,3.5)
place(1,90,2.)
assert read()==[3.]*33
rows=[]
for trial in json.load(sys.stdin):
    for cmd in trial:
        if cmd['reset']:
            s=Session(cmd['course'],challenge=cmd['challenge'],motion_seed=cmd['motionSeed'])
        else:
            s.command(cmd,s.p.tick*DT)
            s.step(s.p.tick*DT)
        r=s.snapshot()
        rows.append([r[k] for k in keys])
print(json.dumps(rows,allow_nan=False))
`],{input:JSON.stringify(commands),maxBuffer:2e6}));

const now=Object.getOwnPropertyDescriptor(performance,'now');
let ms=0,row=0,cart=false;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
const peakFront=[],sides=new Set();
try{
  for(const trial of commands){
    const exposures=new Map();
    let last;
    for(const [i,cmd] of trial.entries()){
      ms+=20;
      const r=await drive(cmd);
      const [depth,pose,time]=rows[row++];
      assert.equal(depth.length,33);
      assert.ok(depth.every(x=>x>=0&&x<=3));
      assert.deepEqual(r.rearDepth,depth);
      const tick=Math.round(r.t/.02),stamp=Math.round(time/.02);
      exposures.set(tick,[r.x,r.y,r.yaw]);
      assert.equal(stamp,5*Math.max(0,Math.floor((tick-1)/5)));
      assert.ok(Math.abs(time-r.rearDepthTime)<1e-8&&time<=r.t+1e-8&&r.t-time<=.100001);
      for(let j=0;j<3;j++){
        assert.ok(Math.abs(r.rearDepthPose[j]-pose[j])<1e-6);
        assert.ok(Math.abs(r.rearDepthPose[j]-exposures.get(stamp)[j])<1e-8);
      }
      if(last&&time===last.rearDepthTime)assert.deepEqual(depth,last.rearDepth);
      if(cmd.paused)assert.equal(r.t,last.t);
      if(cmd.course==='nav'&&!i)assert.ok(Math.abs(depth[16]-2.434)<.002,'west wall');
      if(cmd.challenge==='oncoming'&&Math.abs(pose[2])>170&&depth[16]<2)cart=true;
      if(cmd.challenge==='peak'){
        peakFront.push(r.navDepth);
        assert.ok(depth.every(x=>x===3),'spurious rear return');
      }
      if(cmd.challenge==='rear'){
        // Only the rear pedestrian differs between the two scenes.
        assert.deepEqual(r.navDepth,peakFront[i]);
        const index=depth.indexOf(Math.min(...depth));
        if(depth[index]<1.4)sides.add(Math.sign(index-16));
      }
      last=r;
    }
  }
  assert.ok(cart,'a turn must bring the oncoming cart into the rear sector');
  assert.deepEqual(sides,new Set([-1,0,1]));
}finally{
  if(now)Object.defineProperty(performance,'now',now);
  else delete performance.now;
}
console.log('PASS',row,'rear scans: native/WASM, occlusion, 160° FOV, range, 10 Hz pose, pause, person, cart and wall');
