// A directed overlay on the collision-free ground planner. All lengths in m,
// durations in s, positive joint work in J. Only legacy uses a risk surcharge.
import {scoreRouteCosts} from './nav_cost.js';
import {scoreDriveEnergy,refineDriveEnergy} from './nav_energy.js';
import {scoreP0} from './nav_p0.js';
import {makeNavSpace} from './nav_space.js';
import {chooseCrossing,crossingObs} from './nav_cross.js';

const linkPrefs={
  balanced:{length:.20,seconds:1,joules:.010,risk:11},
  fast:{length:.05,seconds:1,joules:.001,risk:1.5},
  eco:{length:.03,seconds:.08,joules:.025,risk:3},
  ground:{length:.20,seconds:1,joules:.010,risk:11}
};
const linkAngle=a=>Math.atan2(Math.sin(a),Math.cos(a));
const linkDistance=(a,b)=>Math.hypot(b.y-a.y,b.x-a.x);
const linkScore=(route,w)=>Object.keys(w).reduce((s,k)=>s+w[k]*route[k],0);
const linkPose=p=>({x:p.x,y:p.y});

function linkOptions(planner,rails,excluded){
  const options=[];
  for(const rail of rails){
    // Geometry is a survey prior. A second, live depth decision is mandatory.
    const h=2*rail.hz,depth=2*rail.hx,width=2*rail.hy;
    if(rail.kind!=='hurdle'||!planner.boxes.includes(rail)||excluded.has(rail)||
       !(h>0&&h<=.115&&depth>=.03&&depth<=.05&&width>=.95&&width<=1.9&&rail.hz===rail.z))continue;
    const action=chooseCrossing([h,depth,width,2.36,.57,1]);
    if(action==='detour')continue;
    const lane=makeNavSpace(planner.boxes.filter(b=>b!==rail),planner.bounds,planner.surfaces);
    for(const sign of [1,-1]){
      const point=s=>({x:rail.x+sign*s,y:rail.y});
      const entry=point(-3.25),exit=point(1.85);
      if(!lane.visible(entry,exit,.10)||lane.exposure(entry,exit)>0)continue;
      let margin=Infinity;
      for(let i=0;i<=15;i++)margin=Math.min(margin,lane.clearance(point(.35+.1*i))-lane.radius);
      // Reserve space for lateral drift through touchdown and recovery.
      const narrow=Math.min(1,Math.max(0,(.43-margin)/.31));
      const risk=action==='jump'?.12*(h/.11)**2+narrow**2:action==='step'?.03+.15*narrow:.01;
      options.push({entry,exit,rail,sign,action,risk,margin,yaw:sign===1?0:Math.PI});
    }
  }
  return options;
}

// Each state is an oriented exit, so the next approach and its turn cost
// depend only on that state. Ground-only stays available as a separate path.
export function planLinks(planner,rails,start,goal,preference='balanced',method='astar',excluded=new Set(),context={}){
  const legacy=context.mode==='legacy';
  const weights=legacy?(linkPrefs[preference]??linkPrefs.balanced):null;
  const options=linkOptions(planner,rails,excluded);
  const first={path:[linkPose(start)],edges:[],length:0,seconds:0,joules:0,risk:0,legs:[],
    yaw:start.yaw*Math.PI/180,score:0};
  const open=[first],best=new Map();
  let ground=null,alternative=null;
  function extend(row,edge){
    const from=row.path.at(-1),to=edge?edge.entry:goal;
    const drive=planner.search(from,to,method);
    if(!drive.path)return null;
    let yaw=row.yaw,turn=0;
    for(let i=1;i<drive.path.length;i++){
      const a=drive.path[i-1],b=drive.path[i];
      if(linkDistance(a,b)<.015)continue;
      const h=Math.atan2(b.y-a.y,b.x-a.x);
      turn+=Math.abs(linkAngle(h-yaw));yaw=h;
    }
    if(edge){
      turn+=Math.abs(linkAngle(edge.yaw-yaw));yaw=edge.yaw;
    }
    const p={path:row.path.concat(drive.path.slice(1)),edges:row.edges,yaw,
      legs:row.legs.concat({startYaw:row.yaw,distance:drive.length,turn,floor:drive.penalty,bends:drive.path.length-2}),
      length:row.length+drive.length};
    if(edge){
      p.path.push(edge.exit);
      p.edges=row.edges.concat({...edge,approach:drive.path});
      p.length+=linkDistance(edge.entry,edge.exit);
    }else p.tail=drive.path;
    if(!legacy)return p;
    p.seconds=row.seconds+drive.length/.80+1.48*turn+.40*drive.penalty;
    p.joules=row.joules+(52.1+11)*drive.length+80*turn+20*drive.penalty;
    p.risk=row.risk;
    if(edge){
      // Survey-to-exit costs include alignment, scan, run-up, landing
      // and settling. Allow 58 J per stop/start beyond steady traversal.
      const [time,work]={roll:[9,327],step:[9,395],jump:[7.8,650]}[edge.action];
      p.seconds+=time;p.joules+=work+58;p.risk+=edge.risk;
    }else{
      p.seconds+=.9;
    }
    p.score=linkScore(p,weights);
    return p;
  }
  if(!legacy){
    // Enumerate simple sequences rather than discarding a prefix based on
    // the old weighted cost. Reusing an obstacle would introduce cycles.
    const routes=[];
    function visit(row){
      const finish=extend(row,null);
      if(finish)routes.push(finish);
      for(const edge of options){
        if(row.edges.some(e=>e.rail===edge.rail))continue;
        const from=row.path.at(-1);
        // A normal approach connects opposite sides of a surveyed strip.
        if(edge.sign*(edge.rail.x-from.x)<=0||edge.sign*(goal.x-edge.rail.x)<=0)continue;
        const next=extend(row,edge);
        if(next)visit(next);
      }
    }
    visit(first);
    ground=routes.find(q=>!q.edges.length)??null;
    const candidates=routes.filter(q=>q.edges.length);
    if(context.mode!=='collect')scoreRouteCosts(routes,preference,context.period);
    const p0=['robust','peak','mean'].includes(context.mode);
    if(p0||(context.mode??'energy')==='energy')scoreDriveEnergy(routes,preference,context.period,context.stops);
    if(p0&&preference==='eco'&&method==='astar')
      scoreP0(routes,context.period,context.stops,context.model,context.mode);
    const rank=(a,b)=>Number(!!b.preferred)-Number(!!a.preferred)||a.score-b.score||
      (a.pred?.tieJ&&b.pred?.tieJ?a.joules-b.joules:0)||
      b.pred?.success-a.pred?.success||
      a.pred?.tilt-b.pred?.tilt||a.pred?.settle-b.pred?.settle||a.length-b.length;
    alternative=candidates.sort(rank)[0]??null;
    const selected=context.choose?context.choose(routes):
      preference==='ground'?ground:routes.slice().sort(rank)[0]??null;
    return {ground,alternative,selected,routes};
  }
  while(open.length){
    open.sort((a,b)=>b.score-a.score);
    const row=open.pop();
    if(row!==first&&best.get(row.last)!==row)continue;
    if(alternative&&row.score>=alternative.score)break;
    const finish=extend(row,null);
    if(row===first)ground=finish;
    else if(finish&&(!alternative||finish.score<alternative.score))alternative=finish;
    for(const edge of options){
      if(row.edges.at(-1)?.rail===edge.rail)continue;
      const next=extend(row,edge);
      if(!next||next.score>=(best.get(edge)?.score??Infinity))continue;
      next.last=edge;best.set(edge,next);open.push(next);
    }
  }
  const selected=preference!=='ground'&&alternative&&(!ground||alternative.score<ground.score)
    ?alternative:ground;
  return {ground,alternative,selected};
}

const linkStop=()=>({speed:0,vy:0,yaw_rate:0});
export class LinkTrip {
  constructor(nav,r,goal){
    this.nav=nav;
    this.goal=linkPose(goal);
    this.history=[];
    this.previousPoint=linkPose(r);this.travel=0;
    this.service={count:0,planned:[1,2,3,4].includes(nav.serviceStops)?nav.serviceStops:0,
      until:-1,distance:0,point:linkPose(r)};
    this.excluded=new Set();
    this.plan(r);
  }
  event(type,r,action,reason){
    this.history.push({type,action,reason,t:r.t,x:r.x,y:r.y});
  }
  plan(r){
    const n=this.nav,start=performance.now();
    Object.assign(this,planLinks(n.planner,n.links,r,this.goal,n.preference,n.method,this.excluded,{
      mode:n.costMode,period:n.periodMs,stops:this.service.planned-this.service.count,
      choose:this.history.length?null:n.routeChoice
    }));
    if(!this.selected){this.fail('unreachable');return}
    this.feedback=null;this.probe=null;
    if(!this.selected.pred?.p0&&this.selected.pred?.energySupported&&r.energy&&this.selected.path.length>1){
      const p=this.selected.path[1];
      this.probe={point:linkPose(r),distance:0,slip:r.energy.slipM,
        period:n.periodMs??60,heading:Math.atan2(p.y-r.y,p.x-r.x)-r.yaw*Math.PI/180};
    }
    n.goal=this.goal;
    n.path=this.selected.path;
    n.result={path:n.path,length:this.selected.length,method:n.method,
      ms:performance.now()-start,kinds:[],penalty:0};
    this.index=0;n.index=1;n.active=true;
    this.event('choose',r,this.selected.edges[0]?.action??'detour','cost');
    this.leg(r);
  }
  leg(r){
    const n=this.nav;
    this.edge=this.selected.edges[this.index];
    const target=this.edge?.entry??this.goal;
    this.phase=this.edge?'drive':'detour';
    // A nested navigator keeps waypoint smoothing inside this ground leg.
    this.pilot=new n.constructor(n.planner,n.method,'classic');
    this.pilot.ecoProfile=n.forcedProfile??this.selected.profile;
    if(!this.pilot.select(r,target)){this.fail('blocked');return}
    const path=this.edge?.approach??this.selected.tail;
    if(linkDistance(path[0],r)<.03)this.pilot.path=path;
    n.state='moving';
  }
  fail(state){
    this.nav.state=state;this.nav.active=false;
    this.phase=state;
    return linkStop();
  }
  veto(r,reason){
    this.event('veto',r,this.edge.action,reason);
    this.excluded.add(this.edge.rail);
    // An unmapped obstruction behind the rail also blocks the landing bay.
    // Reserve it for every subsequent ground leg, including reverse routes.
    if(reason==='landing'||reason==='view'||reason==='geometry'){
      const {rail,sign}=this.edge;
      this.nav.reserveLanding(rail,sign);
    }
    this.plan(r);
    return {...linkStop(),skill:'detour'};
  }
  step(r){
    const n=this.nav,e=this.edge;
    this.travel+=linkDistance(this.previousPoint,r);this.previousPoint=linkPose(r);
    if(this.probe&&r.energy){
      const s=this.probe;
      s.distance+=linkDistance(s.point,r);
      s.point=linkPose(r);
      if(s.distance>=2){
        this.feedback=refineDriveEnergy(this.selected.pred,s.period,s.heading,s.distance,r.energy.slipM-s.slip);
        this.probe=null;
      }
    }
    // Optional stop/start evaluation schedule. It is independent of the
    // scoring policy, and cannot initiate a stop inside a crossing.
    const service=this.service;
    if(service.planned){
      service.distance+=linkDistance(service.point,r);
      service.point=linkPose(r);
      if(service.count<service.planned&&['drive','detour'].includes(this.phase)&&
         r.speed>.45&&service.distance>(service.count+1)*2.2&&r.t>service.until+.5){
        service.until=r.t+.90;service.count++;
      }
      if(r.t<service.until)return linkStop();
    }
    if(this.phase==='drive'||this.phase==='detour'){
      const cmd=this.pilot.step(r);
      n.state=this.pilot.state;
      if(this.pilot.active)return cmd;
      if(this.pilot.state!=='arrived')return this.fail(this.pilot.state);
      if(!e)return this.fail('arrived');
      this.phase='align';this.since=r.t;this.aligned=null;
    }
    if(this.phase==='align'){
      const error=linkAngle(e.yaw-r.yaw*Math.PI/180);
      n.state='turning';
      if(r.t-this.since>12)return this.veto(r,'pose');
      // Finish the turn on a short straight run-in to unload the tires.
      const approach=e.sign*(e.rail.x-r.x)-2.5;
      if(approach>.04){
        if(!this.aligned&&(approach>.24||Math.abs(error)>.010||Math.abs(r.gyro_z)>.085)){
          const speed=Math.abs(error)>.085?0:Math.min(.33,Math.max(0,approach-.18));
          return {...linkStop(),speed,yaw_rate:Math.max(-.60,Math.min(.60,error*2.2-.18*r.gyro_z))};
        }
        this.aligned=true;
        return {...linkStop(),speed:.37,skill:'align'};
      }
      if(Math.abs(r.y-e.entry.y)>.13||Math.abs(error)>.029||approach<-.12)return this.veto(r,'pose');
      this.since=r.t;this.phase='scan';n.state='moving';
    }
    if(this.phase==='scan'){
      if(r.jumpPhase==='aborted'&&r.t>this.since)return this.veto(r,'pose');
      if(r.t-this.since<.4-1e-6)return {...linkStop(),speed:.55,skill:'scan'};
      const b=r.rail,obs=crossingObs(b,r.speed);
      if(!obs||b.clipped||r.jumpPhase!=='scan')return this.veto(r,'view');
      if(b.landing!=='clear')return this.veto(r,'landing');
      if(Math.abs((e.rail.x-r.x)*e.sign-b.distance)>.08||Math.abs(b.lateral)>.16||
        Math.abs(b.height-2*e.rail.hz)>.012||Math.abs(b.depth-2*e.rail.hx)>.024||
        Math.abs(b.width-2*e.rail.hy)>.25)return this.veto(r,'geometry');
      if(chooseCrossing(obs)!==e.action)return this.veto(r,'policy');
      this.phase=e.action;this.event('cross',r,e.action);
    }
    if(r.jumpPhase==='aborted')return this.veto(r,'pose');
    if(this.phase!=='recover'&&r.jumpPhase!=='done'){
      if(r.t-this.since>7)return this.fail('blocked');
      return {...linkStop(),skill:e.action,speed:.8};
    }
    if(this.phase!=='recover'){
      this.phase='recover';this.since=r.t;
    }
    // Keep the swept landing strip clear until all four wheels have exited.
    const left=e.sign*(e.exit.x-r.x);
    if(r.t-this.since>5)return this.fail('blocked');
    if(left>.045)return {...linkStop(),speed:Math.min(.8,Math.max(.12,2.8*left))};
    if(Math.abs(r.pitch)>3||Math.abs(r.speed)>.048||!n.planner.free(r))return linkStop();
    this.event('clear',r,e.action);
    this.index++;this.leg(r);
    return linkStop();
  }
  remaining(r){
    if(!this.nav.active)return 0;
    const row=this.selected;
    let left=this.phase==='drive'||this.phase==='detour'?this.pilot.remaining(r):0;
    const length=path=>path.reduce((s,p,i)=>s+(i?linkDistance(path[i-1],p):0),0);
    for(let i=this.index;i<row.edges.length;i++){
      const e=row.edges[i];
      if(i>this.index)left+=length(e.approach);
      left+=linkDistance(i===this.index&&this.phase!=='drive'?r:e.entry,e.exit);
    }
    return left+(this.edge?length(row.tail):0);
  }
}
