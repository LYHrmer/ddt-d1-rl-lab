"""Compile the public driver without bundling any vendor mesh."""
from pathlib import Path
import sys,json
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks
from .pulse_policy import ROOT,EDGES,SCALE
from .pulse_course import courses,boxes


def demo():
    # Separate demonstration course, never included in the benchmark.
    row=list(courses('train',3))[-1]
    row.update(name='demo',domain={},speed=2.1,impulses=[])
    for j,(a,h,d) in enumerate(zip(row['sequence'],(.11,.077,.112,.095),(.04,.091,.052,.081))):
        a.update(h=h,d=d)
        row['impulses'].append([a['x'],0.,2.5*(-1)**j,7.*(-1)**j])
    return row


def add(data):
    row=demo()
    data['navChallenges']['nav_hub']['pulse']=boxes(row)
    data['pulse']=dict(**json.loads((ROOT/'actor.json').read_text()),
                       fk=json.loads((ROOT/'kinematics.json').read_text()),
                       goal=row['speed'],edges=EDGES,scale=SCALE.tolist())
    data['pulseTerrain']=dict(goal=row['sequence'][-1]['x']+2.95,surfaces=row['surfaces'],impulses=row['impulses'])


def extend(sources):
    js=sources['drive_adapter.js']
    edits=[
        ("'reef','tack']", "'reef','tack','pulse']"),
        ("['tack','reef'", "['pulse','tack','reef'"),
        ('if(sim)sim.dispose();',"""if(challenge==='pulse')Object.assign(spec,params.pulseTerrain);
    if(sim)sim.dispose();"""),
        ("course==='flat'||fusion?34:20","course==='flat'||fusion||challenge==='pulse'?34:20"),
        ('if(mode===\'classic\')actor.grip=null;',"""if(challenge==='pulse')actor.pulse=new Pulse(params.pulse);
    if(mode==='classic')actor.grip=null;"""),
        ('const cap=vy||yaw_rate ?', 'const cap=actor.pulse?params.pulse.goal:vy||yaw_rate ?'),
        ('state=actor.step(sim,{speed:target,vy,yaw_rate,jump,skill});',"""if(actor.pulse){
      const p=actor.pulse,d=sim.d;
      actor.sense.update(readSensors(sim));
      // External disturbance is part of the environment, outside policy inputs.
      const start=6*sim.base;
      d.xfrc_applied.fill(0,start,start+6);
      for(const [centre,fx,roll,pitch] of route.impulses){
        if(Math.abs(state.x-centre)<.115){
          d.xfrc_applied[start]=fx;
          d.xfrc_applied[start+3]=roll;
          d.xfrc_applied[start+4]=pitch;
        }
      }
      if(target>0&&!side&&!turn){
        const view=p.start===null&&p.tick%3===0?pulseVision(sim,true):null;
        const cmd=p.update(view,actor.sense.position[0],sim.speed,sim.rot,d.qvel.slice(3,6),
          d.qpos.slice(7,23),d.qvel.slice(6,22),actor.sense.position[1],sim.ay);
        state=sim.step(cmd);
        if(p.veto)terminal='veto';
      }else{
        state=sim.step();
        if(p.tick)p.veto=true;
      }
      sim.checkBarriers();
      if(state.x>(p.gate||0)+.055){p.gate=state.x;p.last=p.tick}
      if(p.tick-(p.last||0)>=125)terminal='stall';
      if(Math.abs(state.y)>2.3)terminal='offset';
    }else state=actor.step(sim,{speed:target,vy,yaw_rate,jump,skill});"""),
        ("else if(['pulse','tack'", """else if(actor.pulse&&state.x>=route.goal)terminal=Math.abs(state.y)<.29?'finish':'offset';
    else if(['pulse','tack'"""),
        ('if(actor.orbit?.profile)',"""if(actor.pulse){
    const p=actor.pulse;
    extra.orbitActions=p.actions.slice();
    extra.pulse={phase:p.phase,com:p.com,rates:p.rates,seen:p.seen.length};
  }
  if(actor.orbit?.profile)"""),
    ]
    for old,new in edits:
        if old not in js:raise ValueError(old)
        js=js.replace(old,new)
    sources['drive_adapter.js']="import {Pulse} from './pulse_policy.js';\nimport {jumpVision as pulseVision} from './jump_vision.js';\n"+js


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'pulse')
    pack(site,out,policy='pulse')
    chunks(site,'pulse')
