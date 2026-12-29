"""Flux driver and three separate moving MuJoCo boxes. No benchmark rows."""
import json
import math
from pathlib import Path
import sys

from .arc_local import pack
from .arc_web import build
from .nav_world import box
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/flux'
# Centre (m), amplitude (m), angular rate (rad/s), phase (rad), height (m).
DEMO=((3.90,.112,1.75,2.7,.11),(8.30,.139,1.93,1.4,.09),(12.70,.103,2.12,4.3,.11))


def add(data):
    # The fixed route metadata and the controller are separate. Only the
    # latter reaches the actor, along with its proprioception and depth inputs.
    data['navChallenges']['nav_hub']['flux']=[]
    data['flux']=dict(data['pulse'],flow=json.loads((ROOT/'actor.json').read_text())['w'])
    data['fluxTerrain']=dict(
        movers=[box('hurdle',x+a*math.sin(phi),0.,.02,.80,h) for x,a,w,phi,h in DEMO],
        rails=[list(spec[:4]) for spec in DEMO],goal=DEMO[-1][0]+DEMO[-1][1]+2.95,
    )


def extend(sources):
    # The standard WASM integrator checks collisions at every 2 ms substep.
    # Reuse its mocap transport for box-shaped, rather than cylindrical, movers.
    wasm=sources['drive_wasm.js']
    old='if(this.motion.people){'
    assert wasm.count(old)==1
    sources['drive_wasm.js']=wasm.replace(old,"""if(this.motion.rails){
            const t=this.motionTicks*.002;
            this.motion.rails.forEach(([x,a,w,phi],i)=>d.mocap_pos[i*3]=x+a*Math.sin(w*t+phi));
          }else if(this.motion.people){""")
    js=sources['drive_adapter.js']
    changes=[
        ("'tack','pulse']", "'tack','pulse','flux']"),
        ("['pulse','tack','reef'", "['flux','pulse','tack','reef'"),
        ("if(challenge==='pulse')Object.assign(spec,params.pulseTerrain);",
         """if(challenge==='pulse')Object.assign(spec,params.pulseTerrain);
    if(challenge==='flux')Object.assign(spec,params.fluxTerrain);"""),
        ("challenge==='pulse'?34:20", "challenge==='pulse'||challenge==='flux'?34:20"),
        ("const mode=stairPolicy!=='auto'?", "const mode=challenge==='flux'?'flux':stairPolicy!=='auto'?"),
        ("if(motion)sim.motion=motion;", """if(motion)sim.motion=motion;
    if(challenge==='flux'){
      sim.motion={rails:spec.rails};
      actor.flux=new Flux(params.flux);
      actor.cycles=[];
      // Resolve real collider indices once. The positions are display-only.
      spec.railIds=spec.movers.map((_,i)=>sim.geometry.findIndex(g=>g.name==='barrier_cart_'+i));
      if(sim.barriers.size!==spec.movers.length||spec.railIds.some(i=>!sim.barriers.has(i)))
        throw Error('未找到移动横障碰撞体');
    }"""),
        ("const cap=actor.pulse?", "const cap=actor.flux?params.flux.goal:actor.pulse?"),
        ("carry=paused || !started ?", "carry=paused || !started || (actor.flux&&blocked&&!stop) ?"),
        ("""if(actor.pulse){
      const p=actor.pulse,d=sim.d;""", """if(actor.flux){
      const p=actor.flux,d=sim.d;
      actor.sense.update(readSensors(sim));
      if(target>0&&!side&&!turn){
        const expose=p.tick%3===0;
        const view=expose?pulseVision(sim,true):null;
        if(expose){
          actor.railDistance=view?.distance??null;
          const depth=sim.depth();
          actor.grid=opticalGrid(depth);
          actor.captureNavDepth(sim,depth);
        }
        const cmd=p.update(view,actor.sense.position[0],sim.speed,sim.rot,d.qvel.slice(3,6),
          d.qpos.slice(7,23),d.qvel.slice(6,22),actor.sense.position[1],sim.ay);
        // Monitor all 50 Hz transitions, even between rendered frames.
        if(p.phase>=0){
          if(!actor.activeCycle){
            actor.activeCycle={start:p.tick,stages:[]};
            actor.cycles.push(actor.activeCycle);
          }
          const c=actor.activeCycle;
          if(c.stages.at(-1)!==p.stage)c.stages.push(p.stage);
          c.duration=(p.tick-c.start+1)*.02;
          c.updates=p.updates;
        }else actor.activeCycle=null;
        state=sim.step(cmd);
        actor.front=sim.applied[2]<-.125;
        actor.rear=sim.applied[10]<-.125;
        if(p.veto)terminal='veto';
      }else{
        state=sim.step();
        if(p.tick)terminal='veto';
      }
      if(state.x>(actor.fluxGate||0)+.055){actor.fluxGate=state.x;actor.fluxLast=p.tick}
      if(p.tick-(actor.fluxLast||0)>=125)terminal='stall';
      if(Math.abs(state.y)>2.3)terminal='offset';
      if(p.tick>=1200*route.rails.length+300&&state.x<route.goal)terminal='timeout';
    }else if(actor.pulse){
      const p=actor.pulse,d=sim.d;"""),
        ("else if(actor.pulse&&state.x>=route.goal)",
         """else if(actor.flux&&terminal){/* Retain a veto on the final step. */}
    else if((actor.pulse||actor.flux)&&state.x>=route.goal)"""),
        ("""if(actor.pulse){
    const p=actor.pulse;""", """let displayBoxes=route.boxes||[];
  if(actor.flux){
    const p=actor.flux;
    extra.orbitActions=p.actions.slice();
    extra.flux={stage:p.stage??'cruise',phase:p.phase??-1,velocity:p.velocity??null,
      tracked:p.track.length>=3,range:actor.railDistance??null,updates:p.updates,rates:p.rates,com:p.com,
      cycles:actor.cycles.map(c=>({...c,stages:c.stages.slice()}))};
    displayBoxes=route.movers.map((b,i)=>({...b,x:sim.d.geom_xpos[3*route.railIds[i]]}));
  }
  if(actor.pulse){
    const p=actor.pulse;"""),
        ("target:actor.vx,vy:", "target:actor.flux?(moving&&!terminal?params.flux.goal:0):actor.vx,vy:"),
        ("boxes:route.boxes||[]", "boxes:displayBoxes"),
    ]
    for old,new in changes:
        if old not in js:raise ValueError(old)
        js=js.replace(old,new)
    sources['drive_adapter.js']="import {Flux} from './flux_policy.js';\n"+js


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'flux')
    pack(site,out,policy='flux')
    chunks(site,'flux')
