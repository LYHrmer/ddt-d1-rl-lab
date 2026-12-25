// node d1_mac/test_jump_vision.mjs SITE
// Replay identical body poses, then independently cast every D435 ray in WASM.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {jumpVision} from './jump_vision.js';

const site=resolve(process.argv[2]||'.mac-cache/site');
const {Physics,loadMuJoCo,makeXML}=await import(pathToFileURL(resolve(site,'drive_wasm.js')).href);
const M=await loadMuJoCo('./mujoco');
const robot=readFileSync('.d1-mjcf/robot.xml','utf8');
const cases=JSON.parse(execFileSync(process.env.PYTHON||'.venv_mac/bin/python',
  ['-m','d1_mac.test_jump_vision','--packets']));
let count=0;
for(const {boxes,frames} of cases){
  const sim=new Physics(M,makeXML(robot,{profile:[],boxes}),20,'quad');
  try{
    for(const [pose,expected] of frames){
      sim.d.qpos.set(pose);
      M.mj_forward(sim.m,sim.d);
      assert.deepEqual(jumpVision(sim),expected);
      count++;
    }
  }finally{sim.dispose()}
}
console.log('PASS',count,'native and WASM obstacle packets in',cases.length,'static scenes');
