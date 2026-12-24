// node d1_mac/test_nav_depth.mjs SITE — compare D435 exposures in both engines.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const site=resolve(process.argv[2]||'.mac-cache/site');
const {config,drive,navigationRanges}=await import(pathToFileURL(resolve(site,'drive_adapter.js')).href);
const fetch=globalThis.fetch;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(readFileSync(resolve(site,'controller.json')));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected asset '+url);
  };
  await config();
}finally{globalThis.fetch=fetch}
assert.equal(navigationRanges([],[],0),null);

const cmd={speed:.4,vy:.08,yaw_rate:.35};
const cases=[['nav','off'],...['off','center','left','right'].map(key=>['nav_hub',key])];
const native=JSON.parse(execFileSync(process.env.PYTHON||'.venv_mac/bin/python',['-c',`
import json, sys
from d1_mac.drive_server import Session, DT
cases,cmd=json.load(sys.stdin)
keys=('navDepth','navDepthTime','navDepthPose')
blind=Session('nav',blind=True).snapshot()
assert all(blind[k] is None for k in keys)
rows=[]
for course,challenge in cases:
    s=Session(course,challenge=challenge)
    for i in range(36):
        if i:
            s.command(cmd,s.p.tick*DT)
            s.step(s.p.tick*DT)
        r=s.snapshot()
        rows.append([r[k] for k in keys])
print(json.dumps(rows,allow_nan=False))
`],{input:JSON.stringify([cases,cmd])}));
const now=Object.getOwnPropertyDescriptor(performance,'now');
let ms=0,row=0;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
try{
  for(const [course,challenge] of cases){
    const poses=[];
    for(let i=0;i<36;i++){
      ms+=20;
      const r=await drive({course,challenge,...cmd,reset:i===0});
      const [depth,time,pose]=native[row++];
      const exposure=5*Math.max(0,Math.floor((i-1)/5)); // sample before stepping
      poses.push([r.x,r.y,r.yaw]);
      assert.equal(depth.length,13);
      assert.deepEqual(r.navDepth,depth);
      assert.ok(Math.abs(r.navDepthTime-time)<1e-8&&Math.abs(time-.02*exposure)<1e-8);
      for(let j=0;j<3;j++){
        assert.ok(Math.abs(pose[j]-r.navDepthPose[j])<1e-6);
        assert.ok(Math.abs(poses[exposure][j]-r.navDepthPose[j])<1e-8);
      }
      if(!i&&course==='nav_hub'){
        if(challenge==='off')assert.ok(depth.every(d=>d===4));
        else assert.ok(Math.abs(depth[6]-1.96)<.01);
        if(challenge==='left')assert.ok(depth[8]<depth[4]);
        if(challenge==='right')assert.ok(depth[4]<depth[8]);
      }
    }
  }
}finally{
  if(now)Object.defineProperty(performance,'now',now);
  else delete performance.now;
}
console.log('PASS',row,'native and WASM depth packets, exposure poses and timestamps');
