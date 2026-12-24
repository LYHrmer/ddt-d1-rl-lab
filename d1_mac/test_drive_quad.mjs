// Paired off-road audit of an actual Pages build. Run via python -m d1_mac.web_quad SITE.
// Only this scorer sees route geometry. The driver receives a command and sensor data.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const dir=resolve(process.argv[2]);
const local=name=>import(pathToFileURL(resolve(dir,name)).href);
const {loadMuJoCo,makeXML,Physics}=await local('drive_wasm.js');
const {Navigator}=await local('drive_adapter.js');
const {courses,...weights}=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const M=await loadMuJoCo('./mujoco');
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const {routes,arms,policy,initial,radius,speed,traction,relay,options,stride,searchStride,tempo,searchTempo,support,searchSupport,range,searchRange,flow,searchFlow,switches=[]}=JSON.parse(readFileSync(0));
assert.deepEqual(weights.quad,policy);
const {TractionMetrics}=traction?await import('./test_drive_traction.mjs'):{};
if(traction)assert.deepEqual(weights.traction,traction);
if(flow)assert.deepEqual(weights.flow,flow);
if(range)assert.deepEqual(weights.range,range);
if(support)assert.deepEqual(weights.support,support);
if(tempo)assert.deepEqual(weights.tempo,tempo);
if(stride)assert.deepEqual(weights.stride,stride);
if(relay)assert.deepEqual(weights.relay,relay);
const deg=180/Math.PI,mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const peak=a=>Math.max(...a.map(Math.abs));

function run(route,arm){
  const summit=arm==='summit',disabled=arm==='no_depth';
  const params=searchFlow?{...weights,flow:options[arm]}:searchRange?{...weights,range:options[arm]}:searchSupport?{...weights,support:options[arm]}:searchTempo?{...weights,tempo:options[arm]}:searchStride?{...weights,stride:options[arm]}:options?{...weights,relay:options[arm]}:arm==='initial'?{...weights,quad:initial}:weights;
  const metrics=traction&&!options?new TractionMetrics():null;
  const mode=searchFlow?'flow':flow?(arm==='old'?'range':'flow'):
             searchRange?'range':range?(arm==='old'?'support':'range'):
             searchSupport?'support':support?(arm==='old'?'tempo':'support'):
             searchTempo?'tempo':tempo?(arm==='old'?'stride':'tempo'):
             searchStride?'stride':stride?(arm==='old'?'relay':'stride'):options?'relay':relay?(arm==='old'?'traction':'relay'):
             traction&&arm!=='old'?'traction':summit?'fusion':'quad';
  const nav=new Navigator(params,mode,{feedback:arm!=='no_contact'});
  // Keep the published camera and drivetrain settings of each policy.
  const sim=new Physics(M,makeXML(xml,route),summit?34:20,summit?true:'quad');
  try {
    if(disabled)sim.depth=()=>null;
    // Omit copying render meshes, not the physics, depth rays or actuator FIFO.
    sim.state=()=>null;
    for(let i=0;i<10;i++)nav.step(sim);
    const {id:name,seed,layout,goal}=route;
    const {d}=sim,stones=d.qpos.slice(23),slide_mm=Array(sim.rockCount).fill(0);
    const q=[],wh=[],peak_flex=[0,0,0,0];
    let reach=0,rebound=0;
    let terminal='timeout',max_split_rad=0,smooth=0,valid_ticks=0;
    const limit=Math.ceil((goal/Math.min(speed,...switches.map(t=>t[1]))*1.6+3)/.02);
    let command=speed,next=0;
    for(let i=0;i<=limit;i++){
      if(next<switches.length&&i>Math.ceil(switches[next][0]/.02))command=switches[next++][1];
      if(i)nav.step(sim,{speed:command});
      if(searchFlow){reach=Math.max(reach,nav.quad.reach||0);rebound=Math.max(rebound,nav.quad.rebound||0)}
      metrics?.record(route,sim,nav);
      globalThis.recordStrideFrame?.(arm,sim,nav);
      const [x,y]=d.qpos;
      const legs=peak_flex.map((_,j)=>-.4*sim.applied[4*j+2]);
      q.push({x,y,command,v:d.qvel[0],roll:sim.roll*deg,pitch:sim.pitch*deg,yaw:sim.yaw*deg,legs});
      wh.push(sim.wheels.map(j=>d.geom_xpos.slice(3*j,3*j+3)));
      for(let j=0;j<4;j++){
        if(i)smooth+=Math.abs(legs[j]-q[i-1].legs[j]);
        peak_flex[j]=Math.max(peak_flex[j],legs[j]);
        if(j%2)max_split_rad=Math.max(max_split_rad,Math.abs(legs[j]-legs[j-1]));
      }
      if(nav.quad?.valid.some(Boolean))valid_ticks++;
      for(let j=0;j<slide_mm.length;j++){
        const k=7*j;
        slide_mm[j]=Math.max(slide_mm[j],1000*Math.hypot(d.qpos[23+k]-stones[k],d.qpos[24+k]-stones[k+1]));
      }
      if(Math.cos(sim.pitch)*Math.cos(sim.roll)<Math.cos(.9))terminal='fallen';
      else if(x< -2.4||Math.abs(y)>route.width/2-.32)terminal='outside';
      else if(x>=goal||(searchFlow&&x>=Number(process.env.D1_FLOW_LIMIT)))terminal='finish';
      else if(i>=125&&x-q[i-125].x<.04)terminal='stall';
      else continue;
      break;
    }
    const final=q.at(-1),roll_deg=peak(q.map(t=>t.roll)),pitch_deg=peak(q.map(t=>t.pitch));
    const yaw_deg=peak(q.map(t=>t.yaw)),max_y_m=peak(q.map(t=>t.y));
    const passed=terminal==='finish',v=q.slice(Math.min(50,q.length-1)).map(t=>t.v);
    const stable=passed&&roll_deg<12&&pitch_deg<12&&yaw_deg<15&&max_y_m<.2;
    // Match quad_audit.run: alignment at the closest sample, and commanded
    // flexion plus physical wheel rise before the initial leading edge.
    const events=[];
    for(const g of route.pieces){
      if(!/^(rock|split|low)_/.test(g.name))continue;
      const [a,b]=g.size,[w,,,z]=g.quat,c=1-2*z*z,s=2*z*w,[cx,cy]=g.pos;
      const entry=cx-a*Math.abs(c)-b*Math.abs(s);
      for(const leg of cy>0?[0,2]:[1,3]){
        let nearest=Infinity,aligned=false,crossed=false,lifted=false,early=false,peak_mm=0;
        for(let i=0;i<wh.length;i++){
          const [x,y,h]=wh[i][leg],d=entry-x;
          if(Math.abs(d)<nearest){
            nearest=Math.abs(d);
            aligned=Math.abs(y-cy)<=a*Math.abs(s)+b*Math.abs(c)+.025;
          }
          if(d<=0)crossed=true;
          if(d>0&&d<.24){
            peak_mm=Math.max(peak_mm,(h-radius)*1000);
            if(q[i].legs[leg]>.05&&h-radius>.010){lifted=true;early||=d>radius}
          }
        }
        aligned&&=crossed;
        events.push({piece:g.name,leg,crossed,aligned,lifted:aligned&&lifted,early:aligned&&early,
                     peak_mm:+peak_mm.toFixed(3)});
      }
    }
    if(disabled)assert.equal(valid_ticks,0);
    assert.ok(Number.isFinite(final.x+roll_deg+pitch_deg+yaw_deg));
    const recovery=searchFlow&&switches.length?{
      reach,rebound,
      // Velocity reversal and weakest one-second progress after the start.
      rollback:q.slice(1).reduce((r,t,i)=>r+Math.max(0,q[i].x-t.x),0),
      slowest:Math.min(...q.slice(50).map((t,i)=>t.x-q[i].x))
    }:{};
    return {...recovery,...metrics?.finish(events),name,seed,layout,goal,speed,...(switches.length?{switches}:{}),terminal,passed,stable,time_s:(q.length-1)*.02,x:final.x,
            max_y_m,roll_deg,pitch_deg,yaw_deg,roll_rms_deg:Math.sqrt(mean(q.map(t=>t.roll*t.roll))),
            mean_mps:mean(v),speed_rmse:Math.sqrt(mean(v.map((x,k)=>(x-q[k+Math.min(50,q.length-1)].command)**2))),min_mps:Math.min(...v),
            slide_mm,peak_flex,max_split_rad,smooth:smooth/(4*(q.length-1)),valid_ticks,events,
            targets:events.length,lifted:events.filter(e=>e.lifted).length,aligned:events.filter(e=>e.aligned).length};
  } finally {sim.dispose()}
}

for(const route of routes){
  const pressure={'quad_cross:44112':'quad_44112','quad_cross:43202':'quad_43202',
                  'quad_split:43202':'quad_43202_slow','quad_split:44111':'quad_44111'};
  if(stride){
    pressure['quad_cross:48108']='quad_48108';
    pressure['quad_split:48131']='quad_48131';
  }
  if(tempo){
    pressure['quad_cross:50123']='quad_50123';
    if(speed===.52)pressure['quad_split:48131']='quad_48131_slow';
  }
  if(support||searchSupport){
    pressure['quad_cross:52101']='quad_52101';
    pressure['quad_split:52124']='quad_52124';
  }
  if(range||searchRange){
    pressure['quad_split:54122']='quad_54122_split';
    pressure['quad_split:54123']='quad_54123_split';
    pressure['quad_cross:54123']='quad_54123_cross';
  }
  const stress=relay?pressure[route.id+':'+route.seed]:
               traction&&route.seed===44112&&route.id==='quad_cross'?'quad_44112':null;
  if(!route.seed||stress){
    const packed=courses.find(c=>c.id===(stress||route.id));
    for(const k of ['goal','width','pieces'])assert.deepEqual(packed[k],route[k]);
  }
  const row=Object.fromEntries(arms.map(arm=>{
    const r=run(route,arm);
    if(options){
      r.early=r.events.filter(e=>e.early).length;
      if(searchFlow||searchStride||searchTempo||searchSupport||searchRange)r.rear_early=r.events.filter(e=>e.early&&e.leg>=2).length;
      delete r.events;
    }
    return [arm,r];
  }));
  console.log(JSON.stringify(row,(_,n)=>typeof n==='number'?+n.toFixed(7):n));
  console.error(route.id,route.seed,arms.map(k=>k+'='+row[k].terminal).join(' '));
}
