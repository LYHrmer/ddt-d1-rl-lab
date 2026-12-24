// node d1_mac/test_people_world.mjs SITE — test the scene independently of PPO.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]||'.mac-cache/site');
const {config,drive}=await import(pathToFileURL(resolve(dir,'drive_adapter.js')).href);
const {generatePeople,peopleModes}=await import('./nav_people.js');
const fetch=globalThis.fetch;
try{
  globalThis.fetch=async url=>{
    if(String(url).startsWith('./controller.json'))return new Response(readFileSync(resolve(dir,'controller.json')));
    if(String(url).endsWith('/robot.xml'))return new Response(readFileSync('.d1-mjcf/robot.xml'));
    throw Error('Unexpected asset '+url);
  };
  await config();
}finally{globalThis.fetch=fetch}

// Walkers must not overlap each other, the blind corner or the station desks,
// even when the robot stops. A completed run must leave the goal unobstructed.
for(const mode of peopleModes)for(const seed of [0,42,106,391,7419,65073,999999]){
  for(const react of [false,true]){
    const {people,boxes}=generatePeople(mode,seed,react);
    const crossed=new Set();
    const count={dense:8,peak:12,rear:13}[mode];
    if(count)assert.equal(people.length,count);
    if(mode==='rear'){
      const peak=generatePeople('peak',seed,react);
      assert.deepEqual(boxes,peak.boxes);
      assert.deepEqual(people.slice(0,-1),peak.people);
      const p=people.at(-1),crossing=p.delay+Math.abs(p.y)/p.speed;
      assert.ok(p.x>=-1.4&&p.x<=-1.25&&crossing>=3.4&&crossing<=4.3);
    }
    for(let tick=1;tick<=8000;tick++){
      for(const p of people)p.advance(tick,[Math.min(4.8,tick*.001),0],[tick<4800?.5:0,0]);
      if(tick%10)continue;
      for(const [index,p] of people.entries()){
        assert.ok(Math.abs(p.y)<2.98);
        if(count){
          const rear=mode==='rear'&&index===12;
          if(Math.abs(p.y)<.05&&(rear?p.x<0:p.x>1.5&&p.x<3.85))crossed.add(index);
          assert.ok(Math.hypot(p.x,p.y)>.78);
          assert.ok(Math.hypot(4.8-p.x,p.y)>.84);
        }
        for(const q of people.slice(0,index))assert.ok(Math.hypot(p.x-q.x,p.y-q.y)>=.44);
        for(const b of boxes)assert.ok(Math.hypot(Math.max(0,Math.abs(p.x-b.x)-b.hx),
                                                Math.max(0,Math.abs(p.y-b.y)-b.hy))>.22);
        if(tick>=4800)assert.ok(Math.hypot(4.8-p.x,p.y)>.84);
      }
    }
    if(count)assert.equal(crossed.size,count,'every pedestrian should traverse the route');
  }
}

const trials=[],reactive=['social','rush','peak','rear'];
for(const challenge of peopleModes){
  // Deliberately drive straight into the flow. The second run on the other
  // side nudges D1 forward and stops, while walkers continue crossing.
  const social=reactive.includes(challenge);
  for(const [motionSeed,peopleReact] of [[42,true],[106,true],...(social?[[42,false]]:[])]){
    const commands=[{reset:true,challenge,motionSeed,peopleReact},{}];
    const wait=motionSeed===106;
    for(let j=0;j<(wait?540:280);j++)commands.push({speed:wait&&j>=4?0:.8,paused:j>=8&&j<13});
    trials.push(commands);
  }
}

const rows=JSON.parse(execFileSync(process.env.PYTHON||'.venv_mac/bin/python',['-c',`
import json,sys
import mujoco as mj
import numpy as np
from d1_mac.drive_server import Session, DT
rows=[]
for trial in json.load(sys.stdin):
    hidden=visible=False
    for cmd in trial:
        if cmd.get('reset'):
            s=Session('nav_hub',challenge=cmd['challenge'],motion_seed=cmd['motionSeed'],
                      people_react=cmd['peopleReact'])
        else:
            s.command(cmd,s.p.tick*DT)
            s.step(s.p.tick*DT)
        r=s.snapshot()
        for i,c in enumerate(r['movers']):
            geom=s.p.d.geom(f'barrier_person_{i}')
            assert geom.xpos.tolist()==[c['x'],c['y'],c['z']]
        # Check the pillar actually blocks a ray within the camera's front
        # sector before the same walker emerges at its edge.
        if r['motionKind']=='blind' and r['motionSeed']==106:
            d,m=s.p.d,s.p.m
            origin=d.body('d435').xpos
            vec=d.geom('barrier_person_0').xpos-origin
            vec[2]=-.12
            if 0<vec[1]<.55*vec[0]:
                hit=np.zeros(1,np.int32)
                mj.mj_ray(m,d,origin,vec/np.linalg.norm(vec),np.array([1,0,0,0,0,0],np.uint8),True,-1,hit)
                name=m.geom(int(hit[0])).name
                if name=='barrier_'+str(len(s.world.boxes)-1):
                    hidden=True
                if name=='barrier_person_0' and hidden:
                    visible=True
        rows.append([r[k] for k in ('motionTime','motionKind','motionSeed','movers','navDepth','status')])
        if s.terminal:break
    if r['motionKind']=='blind' and r['motionSeed']==106:assert visible
print(json.dumps(rows,allow_nan=False))
`],{input:JSON.stringify(trials),maxBuffer:12e6}));

const original=Object.getOwnPropertyDescriptor(performance,'now');
let ms=0,n=0;
Object.defineProperty(performance,'now',{value:()=>ms,configurable:true});
try{
  for(const commands of trials){
    let prev,r,yielded=false,emerged=false;
    const {challenge,motionSeed,peopleReact}=commands[0];
    for(const [i,cmd] of commands.entries()){
      ms+=20;
      r=await drive({course:'nav_hub',...cmd});
      const [time,kind,seed,people,depth,status]=rows[n++];
      assert.deepEqual([r.motionTime,r.motionKind,r.motionSeed,r.status],[time,kind,seed,status]);
      assert.deepEqual(r.navDepth,depth);
      assert.equal(r.movers.length,people.length);
      assert.ok(r.boxes.every(b=>b.kind!=='person'));
      if(kind==='blind'){
        const b=r.boxes.at(-1);
        assert.equal(b.kind,'pillar');
        assert.equal(Math.sign(b.y),seed===42?-1:1);
        if(!i)assert.equal(depth[6],4);
        if(depth[6]<3)emerged=true;
      }
      if(cmd.paused||i===1)assert.deepEqual(r.movers,prev.movers);
      for(const [k,p] of r.movers.entries()){
        const a=people[k];
        assert.deepEqual([p.kind,p.interactive,p.yielding],['person',a.interactive,a.yielding]);
        for(const key of ['x','y','z','vx','vy','heading'])
          assert.ok(Math.abs(p[key]-a[key])<1e-7,kind+' '+time+' '+key);
        assert.deepEqual(r.bodies['person_'+k].pos,[p.x,p.y,p.z]);
        yielded ||= p.yielding;
      }
      if(status==='collision')break;
      prev=r;
    }
    if(motionSeed===42){
      assert.equal(r.status,'collision');
      assert.equal(yielded,peopleReact&&reactive.includes(challenge));
    }
    if(motionSeed===106&&challenge==='blind')assert.ok(emerged);
  }
  assert.equal(n,rows.length);
}finally{
  if(original)Object.defineProperty(performance,'now',original);
  else delete performance.now;
}
console.log('PASS',n,'native/WASM pedestrian poses, occlusion, interaction, pause, yield and contact');
