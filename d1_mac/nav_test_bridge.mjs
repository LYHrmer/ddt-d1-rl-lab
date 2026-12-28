import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {pathToFileURL} from 'node:url';

// Only the evaluator keeps simulator x/y. Verify the driver actually supplies
// odometry at every sample, including the first frame after reset.
export function odometry(packet,observation,sense){
  if(!sense)return observation;
  assert.equal(packet.sensePose?.length,2);
  const [x,y]=packet.sensePose;
  assert.ok(Number.isFinite(x)&&Number.isFinite(y));
  return {...observation,x,y};
}

// Each simulator receives the same held commands. The native side has no
// route or target. Reuse its process to avoid repeated Python imports.
export async function native(dt,withPoses=false,previousJump=false,sense=false){
  const bridge=`
import json,sys
from d1_mac.drive_server import Session, DT
override = None
for line in sys.stdin:
    req = json.loads(line)
    if req.get('meterEnd'):
        print(json.dumps(s.sensors.energy.evaluate(),allow_nan=False))
        continue
    if req.get('reset'):
        # A test-only friction override. Restore the cached world before reset.
        if override is not None:
            s.p.m.geom_friction[:,0] = override
            override = None
        options = {'stair_policy':'${process.env.D1_TEST_ARC==='1'?'arc':process.env.D1_TEST_ORBIT==='1'?'orbit':'sense'}'} if ${sense?'True':'False'} else {}
        s = Session('nav_hub', challenge=req['challenge'], **options)
        if ${previousJump==='recovery'?'True':'False'}:
            from d1_mac.jump_recovery import recovery_weights
            from d1_mac.grip_online import Online
            s.crossing.weights = recovery_weights()
            s.grip = Online()
        elif ${previousJump==='power'?'True':'False'}:
            from d1_mac.jump_motor import power_weights
            from d1_mac.grip_policy import Grip
            s.crossing.weights = power_weights()
            s.grip = Grip()
        elif ${previousJump?'True':'False'}:
            from d1_mac.jump_motor import motor_weights
            s.crossing.weights = motor_weights()
            s.grip = None
        delay, pending = 0, []
        if req.get('domain') is not None:
            from d1_mac.p0_meter import apply_domain, P0Meter
            domain = req['domain']
            apply_domain(s.p,domain)
            s.sensors.energy = P0Meter(s.p,domain)
            delay = int(domain.get('delay',0))
            assert 0 <= delay <= 4
        if req.get('motorParameters') is not None:
            from d1_mac.energy_meter import EnergyMeter, DEFAULTS
            k = req['motorParameters']
            if set(k)!=set(DEFAULTS):
                raise ValueError('Provide the complete D1 parameter set')
            s.sensors.energy = EnergyMeter(s.p,k)
        mu = req.get('surfaceMu')
        if mu is not None:
            if not .25<=mu<=1.4:
                raise ValueError('surfaceMu outside [0.25,1.4]')
            override = s.p.m.geom_friction[:,0].copy()
            s.p.m.geom_friction[:,0] = mu
    else:
        if delay==0:
            s.command(req, s.p.tick*DT)
        for i in range(req['ticks']):
            if delay:
                pending.append(req if i==0 else None)
                if len(pending)>delay:
                    cmd=pending.pop(0)
                    if cmd is not None:
                        s.command(cmd,s.p.tick*DT)
            s.step(s.p.tick*DT)
    r = s.snapshot()
    fields = 'x y t yaw pitch speed lateral_speed gyro_z status navDepth navDepthTime navDepthPose challenge'
    if ${sense?'True':'False'}:
        r['senseCounts'] = s.sense.counts if s.sense is not None else {}
        fields += ' senseCounts sensePose'
    if 'jumpPhase' in r:
        fields += ' jumpPhase airborne'
    if 'rail' in r:
        fields += ' rail skill trigger wheelContact z'
    if 'workJ' in r:
        fields += ' workJ roll'
    if 'energy' in r:
        fields += ' energy'
    if 'landing' in r:
        fields += ' landing'
    if ${withPoses?'True':'False'}:
        fields += ' poses movers'
        r['bottom']=float(min(s.p.d.geom_xpos[s.p.w,2])-.087)
        fields += ' bottom'
    if req.get('reset'):
        fields += ' boxes width profile surfaces'
    print(json.dumps({k:r[k] for k in fields.split()}, allow_nan=False))
`;
  const child=spawn(process.env.PYTHON||'.venv_mac/bin/python',['-u','-c',bridge],
                    {stdio:['pipe','pipe','inherit']});
  await once(child,'spawn');
  const exit=once(child,'exit');
  const packets=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  return {
    async send(cmd){
      child.stdin.write(JSON.stringify({...cmd,ticks:dt/20})+'\n');
      const line=await packets.next();
      assert.ok(!line.done,'Native Session exited without a packet');
      return JSON.parse(line.value);
    },
    async close(){child.stdin.end();assert.equal((await exit)[0],0)}
  };
}
export async function wasm(dt,site,previousJump=false,sense=false){
  const dir=resolve(site||'.mac-cache/site');
  const {drive,config}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')).href);
  const fetch=globalThis.fetch;
  try{
    globalThis.fetch=async url=>{
      if(String(url).startsWith('./controller.json')){
        const config=JSON.parse(readFileSync(resolve(dir,'controller.json')));
        if(previousJump){delete config.gripLoad;delete config.gripAdaptive;delete config.gripWide;delete config.gripJoint}
        if(previousJump&&previousJump!=='recovery')delete config.gripOnline;
        if(previousJump==='recovery')config.jumpMotor=config.jumpRecovery;
        else if(previousJump==='power')config.jumpMotor=config.jumpPower;
        else if(previousJump){config.jumpMotor=config.jumpPrevious;delete config.grip}
        return Response.json(config);
      }
      if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
      throw Error('Unexpected asset '+url);
    };
    await config();
  }finally{globalThis.fetch=fetch}
  let ms=0;
  const original=Object.getOwnPropertyDescriptor(performance,'now');
  Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
  return {
    send(cmd){ms+=dt;return drive({course:'nav_hub',...cmd,...(sense?{stairPolicy:process.env.D1_TEST_ARC==='1'?'arc':process.env.D1_TEST_ORBIT==='1'?'orbit':'sense'}:{})})},
    close(){if(original)Object.defineProperty(performance,'now',original);else delete performance.now}
  };
}
