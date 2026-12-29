// D1 simulator for static sites. Single-thread MuJoCo requires no COOP/COEP.
// Robot inertias, collisions and motors come from the same verified source as fetch_assets.py.
import {moversAt} from './nav_carts.js?v=03e9e76626d2';
const REV = "e7b32d9746df900680641ff2845ffb0b5ffe99ed";
const SHA = "64b7ba2887d011cfaefe22fe589c71596c0fa2ba0c0d64c5533c26fbe7e64757";
const MODEL = "https://raw.githubusercontent.com/DDTRobot/ddt_ros2_control/" + REV +
              "/urdfs/d1_description/mujoco/robot.xml";
const CDN = "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.12.0/";

const enginePack={"sha":"70f991e34b22674611d0cba181a9afb7b66914557c0817d5b5b0f7de10e6d548","parts":["67b6fe3d06c37205e7830428490de997f1685fafcafc595e32d29c290691b7af","cbf2a72f561a8516145b85309f84cc8b4a8642072421ca4a4367a02412c606cf","5155e22b27c90a5a95c3addcccddbf95c599d89f550d6fd2b11ab120839b34dc","46caa0d1fad2e6eaec67f813ddd0a9fa821904afbb6dea4e506b1bc2b6a16c63","9ccbcb7255ce3eb0ec92ccde0fa195d3c10b6941184c85fa4cc44429b7678203","36bb875ce6325ce9eb69e8c8d480eca93b543aa6a339387802014572c9336911","85780d9c76d536ab6c7f579c91d026c1ad2638e5c4fc717323dbba1263e2f006","8f6afc08e1a41cd97530846346708b64905301473065f036e7c96826c1e911ed","79bb860da6fcfbeceed200f6d244c44c1605b8c42545e56137ed42776438d752","636070025cb0f0d15836855abb1a27805986b5cc09b52b61fcdbcc11b611e5ab","1ef863c607e34bbac3007343c31f481c154f99aa8394826ef44b6fb2d8efa382","3d82171acef337da52141605c0c206a1e4f4e7aab7320775166ecd3dea052b00","0aabaee613596888e90cec207b2074960638468ffded7c866f7d28a0b356b393","d03c44679e815bb16a1077771c965166c4b19e446843603ba530b42d6f184f62","aabff345716a1810734301ae4f0c1597c3a2d02ec61305a69362e3a5cdd96099","a187cdf62929e84d55011bdaa97155b5ae6ffbc3daea8e4d2417262f9b8463d4"]};
async function checked(url,sha,timeout,cache,signal){
  const ctrl=new AbortController(),timer=setTimeout(()=>ctrl.abort(),timeout);
  const cancel=()=>ctrl.abort();
  signal?.addEventListener('abort',cancel,{once:true});
  try{
    const response=await fetch(url,{signal:ctrl.signal,cache});
    if(!response.ok)throw Error('HTTP '+response.status);
    const bytes=new Uint8Array(await response.arrayBuffer());
    await verifyEngine(bytes,sha);
    return bytes;
  }finally{
    clearTimeout(timer);
    signal?.removeEventListener('abort',cancel);
  }
}
async function verifyEngine(bytes,sha){
  const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  if(Array.from(hash,n=>n.toString(16).padStart(2,'0')).join('')!==sha)
    throw Error('物理引擎校验失败');
}
async function downloadEngine(base,progress){
  const {sha,parts}=enginePack,blocks=[],stop=new AbortController();
  let next=0,done=0;
  const label=()=> '物理引擎 · 已载入 '+done+' / '+parts.length;
  async function worker(){
    while(next<parts.length&&!stop.signal.aborted){
      const i=next++;
      const url=new URL('part-'+String(i).padStart(2,'0')+'.bin?v='+parts[i].slice(0,12),base);
      for(let attempt=0;;attempt++){
        try{
          blocks[i]=await checked(url,parts[i],15000+attempt*10000,attempt?'reload':'default',stop.signal);
          done++;progress(label());
          break;
        }catch(err){
          if(stop.signal.aborted||attempt>=2||err.message==='HTTP 404')throw err;
          progress(label()+' · 正在重试第 '+(i+1)+' 块');
        }
      }
    }
  }
  progress(label());
  try{
    await Promise.all([worker(),worker(),worker()]);
    const stream=new Blob(blocks).stream().pipeThrough(new DecompressionStream('gzip'));
    const bytes=new Uint8Array(await new Response(stream).arrayBuffer());
    await verifyEngine(bytes,sha);
    return bytes;
  }catch{
    stop.abort();
    progress('分块下载失败，正在载入完整物理引擎…');
    return checked(new URL('mujoco.wasm',base),sha,90000,'default');
  }
}
export async function loadMuJoCo(baseURL=CDN,progress=()=>{}) {
  const url = String(baseURL);
  const root=import.meta.url.startsWith('blob:')?document.baseURI:import.meta.url;
  const base = new URL(url.endsWith('/') ? url : url+'/', root);
  const js=new URL('mujoco.js',base);
  if(!enginePack||typeof document==='undefined'||base.origin!==location.origin||
     !/^https?:$/.test(base.protocol)||typeof DecompressionStream==='undefined'||!globalThis.crypto?.subtle){
    const {default:load}=await import(js.href);
    return load();
  }
  const [{default:load},wasmBinary]=await Promise.all([import(js.href),downloadEngine(base,progress)]);
  progress('正在初始化物理引擎…');
  return load({wasmBinary});
}

export async function loadRobot(url=MODEL) {
  if(url===MODEL&&globalThis.d1Verified){
    const alt='https://cdn.jsdelivr.net/gh/DDTRobot/ddt_ros2_control@'+REV+'/urdfs/d1_description/mujoco/robot.xml';
    return new TextDecoder().decode(await globalThis.d1Verified([url,alt],SHA));
  }
  try { return await verifiedRobot(url); }
  catch(err) {
    if(url!==MODEL) throw err;
    return verifiedRobot('https://cdn.jsdelivr.net/gh/DDTRobot/ddt_ros2_control@'+REV+
                         '/urdfs/d1_description/mujoco/robot.xml');
  }
}

async function verifiedRobot(url) {
  const res = await fetch(url,{signal:AbortSignal.timeout(15000)});
  if (!res.ok) throw Error('D1 模型加载失败 HTTP '+res.status);
  const raw = await res.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256',raw));
  if (Array.from(hash,x=>x.toString(16).padStart(2,'0')).join('')!==SHA)
    throw Error('D1 robot.xml 与指定版本不匹配');
  return new TextDecoder().decode(raw);
}

function ground(terrain) {
  if (typeof terrain==='string') return terrain;
  // Use the exact same floor slabs as native MuJoCo. A single larger
  // box would change wheel contact even inside the original hall.
  if(terrain.floorTiles?.length){
    return terrain.floorTiles.map(([x,y,hx,hy],i)=>{
      if(![x,y,hx,hy].every(Number.isFinite)||hx<=0||hy<=0)throw Error('Invalid floor tile');
      return '<geom name="ground_'+i+'" type="box" group="0" pos="'+x+' '+y+' -.07" size="'+hx+' '+hy+' .07"/>';
    }).join('');
  }
  const p = terrain.profile ?? terrain, w = terrain.width ?? 3.3;
  if (!p.length) return '<geom name="floor" type="plane" size="0 0 .05" group="0"/>';
  if (p.length<2 || !(w>0) || !Number.isFinite(w) ||
      p.some(([x,z],i)=>!Number.isFinite(x)||!Number.isFinite(z)||(i>0 && x<p[i-1][0])))
    throw Error('Invalid terrain profile');
  let xml='';
  for (let i=1;i<p.length;i++) {
    const [a,h]=p[i-1], [b,k]=p[i];
    if (a===b) continue;
    const t=-Math.atan2(k-h,b-a);
    const half=Math.max(.07,Math.abs(h-(p[i-2]?.[1]??h))*.5,Math.abs(k-(p[i+1]?.[1]??k))*.5);
    const pos=[(a+b)/2-half*Math.sin(t),0,(h+k)/2-half*Math.cos(t)];
    const size=[Math.hypot(b-a,k-h)/2,w/2,half];
    xml+='<geom name="ground_'+i+'" type="box" group="0" pos="'+pos.join(' ')+
         '" size="'+size.join(' ')+'" euler="0 '+t+' 0"/>';
  }
  if (!xml) throw Error('Empty terrain');
  return xml;
}

function obstacles(boxes=[]){
  return boxes.map(({x,y,z,hx,hy,hz},i)=>{
    if(![x,y,z,hx,hy,hz].every(Number.isFinite)||Math.min(hx,hy,hz)<=0)
      throw Error('Invalid obstacle');
    return '<geom name="barrier_'+i+'" type="box" group="0" pos="'+[x,y,z].join(' ')+
           '" size="'+[hx,hy,hz].join(' ')+'"/>';
  }).join('');
}

// Same accessory inertia and collision proxies as d435.install, without visual meshes.
const RIG = '<body name="d435_adapter">'+
 '<inertial mass=".05466891569" pos=".300181475 -.024595318 .096824494" fullinertia="2.77088523e-5 .000139112588 .000160168627 -9.965887e-6 -1.881555e-5 -1.596104e-6"/>'+
 '<geom name="adapter_plate" type="box" group="4" pos=".270 -.0275 .092" size=".0355 .0355 .002"/>'+
 '<geom name="adapter_rib1" type="box" group="4" pos=".342 -.031 .1015" size=".046 .002 .005" euler="0 -.145 0"/>'+
 '<geom name="adapter_rib2" type="box" group="4" pos=".342 -.008 .1015" size=".046 .002 .005" euler="0 -.145 0"/>'+
 '<geom name="adapter_seat" type="box" group="4" pos=".38822 -.0175 .11113" size=".0015 .028 .0075" euler="0 .5235987755982988 0"/>'+
 '<body name="d435" pos=".4075 0 .1" euler="0 .5235987755982988 0">'+
 '<geom name="d435_case" type="box" group="5" mass=".075" size=".012525 .045 .0125" pos="-.008225 -.0175 0"/>'+
 '</body></body>';

// The non-planar tracks use the actual oriented MuJoCo boxes. Movable
// stones have independent, unactuated 6-DoF bodies after the D1 in the tree.
function pieceXML(pieces){
  const vector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
  let fixed='',rocks='',count=0;
  for(const p of pieces){
    const {name,pos,quat,size,mass,friction}=p;
    if(p.type!=='box'||!/^[A-Za-z0-9_-]+$/.test(name)||!vector(pos,3)||
       !vector(quat,4)||!vector(size,3)||size.some(h=>h<=0))throw Error('Invalid piece');
    const transform='pos="'+pos.join(' ')+'" quat="'+quat.join(' ')+'"';
    const geom='<geom name="'+name+'" type="box" group="0" size="'+size.join(' ')+'" ';
    if(p.dynamic){
      if(name!=='rock_'+count++||!Number.isFinite(mass)||mass<=0||!vector(friction,3))
        throw Error('Invalid rock');
      rocks+='<body name="'+name+'" '+transform+'><freejoint/>'+geom+
             'mass="'+mass+'" friction="'+friction.join(' ')+'"/></body>';
    }else fixed+=geom+transform+'/>';
  }
  return {fixed,rocks};
}

export function makeXML(raw,terrain=[]) {
  // Transform the pinned vendor file only. Do not evaluate external asset paths.
  const {fixed,rocks}=terrain.pieces?.length?pieceXML(terrain.pieces):{fixed:ground(terrain),rocks:''};
  const movers=(terrain.movers??[]).map(({kind,x,y,z,hx,hy,hz},i)=>{
    if(![x,y,z,hx,hy,hz].every(Number.isFinite)||Math.min(hx,hy,hz)<=0)throw Error('Invalid mover');
    const person=kind==='person',name=(person?'person_':'cart_')+i;
    const shape=person?'cylinder':'box',size=person?[hx,hz]:[hx,hy,hz];
    return '<body name="'+name+'" mocap="true" pos="'+[x,y,z].join(' ')+'">'+
      '<geom name="barrier_'+name+'" type="'+shape+'" group="0" size="'+size.join(' ')+'"/></body>';
  }).join('');
  const surfaces=terrain.surfaces?.flatMap(s=>s.parts)??[];
  const floorDetails=pieceXML(surfaces.map((p,i)=>({...p,name:'terrain_'+i,type:'box'}))).fixed;
  let leg=0;
  const xml = raw.replace(/ meshdir="[^"]*"/,'')
    .replace(/<asset>[\s\S]*?<\/asset>/,'')
    .replace(/<geom\b[^>]*class="visual"[^>]*\/>/g,'')
    .replace(/<sensor>[\s\S]*?<\/sensor>/,'<sensor><accelerometer name="trunk_accel" site="trunk_imu"/></sensor>')
    .replace(/<option([^>]+)\/>/,'<option$1 timestep=".002"><flag multiccd="disable"/></option>')
    .replace(/<geom\b(?=[^>]*type="cylinder")(?=[^>]*class="collision")/g,
             ()=>'<geom name="'+['FL','FR','RL','RR'][leg++]+'_foot_collision"')
    .replace(/<geom\b(?=[^>]*pos="0\.35 0 0")(?=[^>]*class="collision")/,'<geom group="4"')
    .replace('<worldbody>',()=>'<worldbody>'+fixed+obstacles(terrain.boxes)+floorDetails)
    .replace(/<\/body>\s*<\/worldbody>/,RIG+'</body>'+rocks+movers+'</worldbody>');
  if (leg!==4 || xml.includes(' mesh=') || !xml.includes('name="d435"'))
    throw Error('Unexpected D1 model layout');
  return xml;
}

const clamp=(x,max)=>Math.min(max,Math.max(-max,x));
const rest=[0,.8,-1.5,0], scales=[.25,.25,.40,20];
const slice=(x,i,n=3)=>Array.from(x.subarray(i,i+n));
const types=['plane','hfield','sphere','capsule','ellipsoid','cylinder','box','mesh'];
const mul=(m,v)=>[0,3,6].map(i=>m[i]*v[0]+m[i+1]*v[1]+m[i+2]*v[2]);

// Same 50 Hz offsets as drive_server.jump_legs. Keep the normal joint PD,
// wheel limits, one-tick queue and contact dynamics through takeoff and landing.
function jumpLegs(frame){
  let front,rear;
  if(frame<14){
    const scale=[.11,.30,.55,.80,1][Math.min(4,Math.floor(frame/2))];
    front=rear=[0,.231*scale,-.393*scale];
  }else if(frame<19){
    front=[0,.25,.35];rear=[0,.08,.40];
  }else if(frame<29){
    front=[0,.13,-.40];rear=[0,.162,-.40];
  }else if(frame<35){
    front=[0,.094,.082];rear=[0,-.10,-.261];
  }else if(frame<41){
    front=[0,-.002,-.105];rear=[0,-.02,-.105];
  }else front=rear=[0,0,0];
  return [...front,...front,...rear,...rear];
}

// Uncalibrated W/(N m)^2, W/(rad/s)^2 and W per energized axis. Match
// energy_meter.py. Loss coefficients affect the sign of per-axis power,
// so aggregate telemetry cannot rescale clipped draw without a replay.
const motorLosses={wheelCopper:.25,wheelSpeed:.004,wheelIdle:.20,
                   legCopper:.012,legSpeed:.02,legIdle:.12,regen:0};
export class EnergyMeter {
  constructor(sim,coefficients={}){
    const m=sim.m;
    if(m.opt.cone!==1||m.nu!==16)throw Error('Expected D1 elliptic contact model');
    for(let i=0;i<16;i++){
      if(m.actuator_gear[6*i]!==1||m.jnt_dofadr[m.actuator_trnid[2*i]]!==6+i)
        throw Error('Expected direct D1 motor transmissions');
    }
    const k=this.coefficients={...motorLosses,...coefficients};
    if(Object.keys(k).some(key=>!Object.hasOwn(motorLosses,key)||!Number.isFinite(k[key])||k[key]<0)||k.regen>1)
      throw Error('Invalid motor loss coefficients');
    this.integrals=new Float64Array(12);
    this.normal=new Float64Array(4);
    this.weighted=new Float64Array(4);
    this.ticks=this.slipM=this.slipJ=0;
    this.pack={batteryJ:0,peakW:0,peak100W:0,busJ:0,busPeakW:0,nominalPeakW:0,overloadJ:0};
    this.window=new Float64Array(50);
    this.watts=0;
  }

  record(sim){
    const {d,m,wheels}=sim;
    const totals=this.integrals,k=this.coefficients;
    const torque=d.qfrc_actuator,speed=d.actuator_velocity;
    let bus=0,raw=0;
    for(let j=0;j<16;j++){
      const wheel=j%4===3,i=wheel?0:6,t=torque[6+j],w=speed[j],power=t*w;
      const t2=t*t,w2=w*w;
      const electric=wheel?power+k.wheelCopper*t2+k.wheelSpeed*w2+k.wheelIdle:
                           power+k.legCopper*t2+k.legSpeed*w2+k.legIdle;
      totals[i]+=Math.max(0,power);
      totals[i+1]+=Math.max(0,-power);
      totals[i+2]+=t2;
      totals[i+3]+=w2;
      totals[i+4]+=Math.max(0,electric);
      totals[i+5]+=Math.max(0,-electric);
      raw+=Math.max(0,electric);
      bus+=Math.max(0,electric)+k.regen*Math.min(0,electric);
    }
    // Same illustrative 48 V / 40 milliohm pack as LiveMeter. Evaluate
    // the sum of simultaneous motor powers before taking either peak.
    const pack=this.pack,I=Math.min(600,2*bus/(48+Math.sqrt(Math.max(0,48*48-.16*bus))));
    const battery=bus+.04*I*I,j=this.ticks%50;
    this.watts+=battery-this.window[j];
    this.window[j]=battery;
    pack.batteryJ+=.002*battery;
    pack.busJ+=.002*bus;
    pack.overloadJ+=.002*Math.max(0,bus-14400);
    pack.peakW=Math.max(pack.peakW,battery);
    pack.peak100W=Math.max(pack.peak100W,this.watts/50);
    pack.busPeakW=Math.max(pack.busPeakW,bus);
    pack.nominalPeakW=Math.max(pack.nominalPeakW,raw);
    this.ticks++;
    if(!d.ncon)return;
    const {normal,weighted}=this;
    normal.fill(0);weighted.fill(0);
    // Elliptic cone rows are normal followed by the two tangential
    // components. Their relative velocities and forces are simultaneous.
    const force=d.efc_force,vel=d.efc_vel,body=m.geom_bodyid,contacts=d.contact;
    try{
      for(let j=0;j<d.ncon;j++){
        const c=contacts.get(j);
        try{
          const i=c.efc_address;
          if(c.dim<3||i<0||force[i]<=0)continue;
          const a=wheels.indexOf(c.geom1),k=a>=0?a:wheels.indexOf(c.geom2);
          if(k<0||body[a>=0?c.geom2:c.geom1]!==0)continue;
          const v=vel[i+1],w=vel[i+2];
          normal[k]+=force[i];
          weighted[k]+=force[i]*Math.hypot(v,w);
          this.slipJ+=.002*Math.abs(force[i+1]*v+force[i+2]*w);
        }finally{c.delete()}
      }
    }finally{contacts.delete()}
    let slip=0;
    for(let j=0;j<4;j++)if(normal[j]>0)slip+=weighted[j]/normal[j];
    this.slipM+=.002*slip/4;
  }

  snapshot(){
    const stats={elapsedS:this.ticks*.002,slipM:this.slipM,slipJ:this.slipJ,...this.pack};
    const k=this.coefficients;
    let j=0;
    for(const group of ['wheel','leg']){
      for(const name of ['PositiveJ','NegativeJ','Torque2','Speed2','PositiveElectricJ','NegativeElectricJ'])
        stats[group+name]=this.integrals[j++]*.002;
      stats[group+'J']=stats[group+'PositiveElectricJ']-k.regen*stats[group+'NegativeElectricJ'];
    }
    for(const name of ['PositiveJ','NegativeJ','PositiveElectricJ','NegativeElectricJ'])
      stats[name[0].toLowerCase()+name.slice(1)]=stats['wheel'+name]+stats['leg'+name];
    stats.copperJ=k.wheelCopper*stats.wheelTorque2+k.legCopper*stats.legTorque2;
    stats.speedLossJ=k.wheelSpeed*stats.wheelSpeed2+k.legSpeed*stats.legSpeed2;
    stats.idleJ=(4*k.wheelIdle+12*k.legIdle)*stats.elapsedS;
    stats.electricJ=stats.wheelJ+stats.legJ;
    return stats;
  }
}

// Read-only 2 ms monitor. Ignore compression chatter until there have been
// 100 ms without contact, then observe the first touchdown for 400 ms.
export class LandingStats {
  totals={count:0,pitchDeg:0,rollDeg:0,tiltDeg:0,settleS:0,impactG:0};
  watchRail(sim,rail){
    // Test-lane measurement only. Never included in the camera observation.
    this.rail=rail;
    const m=sim.m;
    this.parts=[];
    for(let i=0;i<m.ngeom;i++)if(m.geom_bodyid[i]&&(
      (m.geom_contype[i]&m.geom_conaffinity[rail])||(m.geom_contype[rail]&m.geom_conaffinity[i])
    ))this.parts.push(i);
  }
  armed=0;
  samples=0;
  arm(){
    this.armed=500;
    this.flight=0;
  }
  record(sim){
    const d=sim.d;
    if(this.rail!=null&&(this.armed||this.samples)){
      let gap=this.totals.bodyGapM??.6;
      for(const i of this.parts)gap=Math.min(gap,sim.M.mj_geomDistance(sim.m,d,i,this.rail,.6,null));
      this.totals.bodyGapM=gap;
    }
    if(this.armed){
      this.armed--;
      if(!d.ncon){this.flight++;return}
      if(this.flight<50){this.flight=0;return}
      this.armed=0;
      this.samples=200;
      this.lastBad=0;
      this.totals.count++;
    }
    if(!this.samples)return;
    const t=this.totals,p=Math.abs(sim.pitch)*180/Math.PI,r=Math.abs(sim.roll)*180/Math.PI;
    t.impactG=Math.max(t.impactG,d.qacc[2]/9.81);
    t.pitchDeg=Math.max(t.pitchDeg,p);
    t.rollDeg=Math.max(t.rollDeg,r);
    t.tiltDeg=Math.max(t.tiltDeg,Math.hypot(p,r));
    this.samples--;
    if(!d.ncon||Math.max(p,r)>1||Math.abs(d.qvel[2])>.15||
       Math.max(Math.abs(d.qvel[3]),Math.abs(d.qvel[4]))>.20)this.lastBad=200-this.samples;
    // The final stable interval must last at least 100 ms.
    if(!this.samples&&this.lastBad>150)this.lastBad=200;
    t.settleS=Math.max(t.settleS,this.lastBad*.002);
  }
}

export class Physics {
  constructor(Module,xml,wheelScale=20,wideCamera=undefined) {
    if(wheelScale!==20&&wheelScale!==34)throw Error('Unexpected wheel speed limit');
    this.initialWheelScale=this.wheelScale=wheelScale;
    this.M=Module;
    const m=this.m=Module.MjModel.from_xml_string(xml);
    try {
      const count=(m.nq-23)/7;
      if(!Number.isInteger(count)||count<0||m.nv!==22+6*count||m.nu!==16)
        throw Error('Expected D1 with 16 motors');
      this.rockCount=count;
      this.d=new Module.MjData(m);
      this.names=Array.from({length:m.nbody},(_,i)=>Module.mj_id2name(m,1,i));
      for(let i=0;i<count;i++){
        const body=this.names.indexOf('rock_'+i);
        if(body<0||m.jnt_qposadr[m.body_jntadr[body]]!==23+7*i)
          throw Error('Unexpected rock joint order');
      }
      this.base=this.names.indexOf('base_link');
      this.cam=this.names.indexOf('d435');
      this.geometry=Array.from({length:m.ngeom},(_,i)=>({
        name:Module.mj_id2name(m,5,i)||'', body:this.names[m.geom_bodyid[i]],
        type:types[m.geom_type[i]], size:slice(m.geom_size,i*3)
      }));
      this.barriers=new Set(this.geometry.flatMap((g,i)=>g.name.startsWith('barrier_')?[i]:[]));
      this.wheels=this.geometry.flatMap((g,i)=>g.name.endsWith('_foot_collision')?[i]:[]);
      if(this.wheels.length!==4||this.base<0||this.cam<0) throw Error('Missing D1 wheel or camera');
      this.jac=new Module.DoubleBuffer(3*m.nv);
      this.quat=new Module.DoubleBuffer(4);
      this.contactForce=new Module.DoubleBuffer(6);
      this.initDepth(wideCamera??(this.barriers.size>0));
      this.reset();
    } catch(e){this.dispose(); throw e;}
  }

  reset(x=0,y=0,yaw=0) {
    const {M,m,d}=this;
    this.motionTicks=0;
    M.mj_resetData(m,d);
    d.qpos.set([x,y,.8,Math.cos(yaw/2),0,0,Math.sin(yaw/2)]);
    for(let j=0;j<4;j++) d.qpos.set(rest,7+4*j);
    M.mj_forward(m,d);
    const gap=Math.min(...this.wheels.map(i=>{
      const axis=Math.abs(d.geom_xmat[9*i+8]);
      // Seed the pose just above the reset surface. This probe never reaches an observation.
      const from=slice(d.geom_xpos,3*i);
      from[2]=8;
      const dz=M.mj_ray(m,d,from,[0,0,-1],[1,0,0,0,0,0],true,-1,this.ids,this.normals);
      const floor=dz<0 ? 0 : from[2]-dz;
      return d.geom_xpos[3*i+2]-floor-.087*Math.sqrt(Math.max(0,1-axis*axis))-.02*axis;
    }));
    d.qpos[2]+=.002-gap;
    M.mj_forward(m,d);
    this.obstacleHit=false;
    this.wheelSurface=null;
    this.wheelContact=false;
    this.wheelScale=this.initialWheelScale;
    this.applied=this.last=new Float64Array(16);
    this.driveTorque=null;
    this.tick=this.speed=this.v=this.ax=this.ay=0;
    return this.state();
  }

  // Simulation-only high-speed range. Rescale the queued commands once to
  // preserve the physical reference of the previous 20 ms control tick.
  enableSprint(){
    if(this.wheelScale!==34)return;
    for(let i=3;i<16;i+=4)this.last[i]*=34/80;
    this.wheelScale=80;
  }

  step({base=0,delta=[0,0,0,0,0,0],steer=0,legs=null,jumpFrame=null,driveBias=null}={}) {
    if(Number.isInteger(jumpFrame)&&jumpFrame>=0&&jumpFrame<50){
      base=(13.79*1.20+.40)/20;
      steer=0;
      delta=[0,0,0,0,0,0];
      legs=jumpLegs(jumpFrame);
    }
    if (delta.length!==6 || ![base,steer,...delta].every(Number.isFinite))
      throw Error('Expected finite axle commands');
    if(legs && (legs.length!==12 || !legs.every(Number.isFinite)))throw Error('Invalid lateral gait');
    // Keep both commands on the same one-cycle actuator queue. An
    // optional stair policy requests rad/s offsets and N m feedforward
    // per wheel. Wheel-speed and motor torque hard limits still apply.
    if(driveBias&&(driveBias.length!==4||!driveBias.every(Number.isFinite)))
      throw Error('Invalid axle drive request');
    const {M,m,d}=this, prev=this.last,previousTorque=this.driveTorque;
    this.driveTorque=driveBias?driveBias.slice(2):null;
    this.applied=prev;
    const next=this.last=new Float64Array(16);
    for(let j=0;j<4;j++){
      const k=4*j, a=j<2?0:3;
      next[k+1]=clamp(delta[a]*4,1);
      next[k+2]=clamp(delta[a+1]/.4,1);
      if(legs)for(let i=0;i<3;i++)next[k+i]=clamp(legs[3*j+i]/scales[i],1);
      // Flat and mixed high-speed sessions retain the original 20 rad/s command unit.
      const residual=driveBias?clamp(delta[a+2]+driveBias[j<2?0:1],5):delta[a+2];
      const wheel=base+residual/20+(j%2?steer:-steer)/20;
      next[k+3]=clamp(wheel*(20/this.wheelScale),1);
    }
    for(let s=0;s<5;s++){
      const q=d.qpos,v=d.qvel,ctrl=d.ctrl;
      for(let j=0;j<16;j++){
        const k=j%4, u=prev[j]*(k===3?this.wheelScale:scales[k]);
        ctrl[j]=k===3 ? clamp(.5*(u-v[6+j])+(previousTorque?.[j<8?0:1]??0),this.wheelScale===80?8:4) :
           clamp(450*(rest[k]+u-q[7+j])-12*v[6+j],80);
      }
      for(let i=0;i<2;i++){
        if(this.sense&&s===4&&i===1)this.sense.lag={dq:d.qvel.slice(6,22),gyro:d.qvel.slice(3,6)};
        M.mj_step(m,d);
        this.stairs?.sample();
        if(this.landing)this.landing.record(this);
        if(this.workJ!=null){
          const f=d.actuator_force,v=d.actuator_velocity;
          for(let j=0;j<f.length;j++)this.workJ+=.002*Math.max(0,f[j]*v[j]);
          this.energy?.record(this);
        }
        if(this.motion){
          this.motionTicks++;
          if(this.motion.rails){
            const t=this.motionTicks*.002;
            this.motion.rails.forEach(([x,a,w,phi],i)=>d.mocap_pos[i*3]=x+a*Math.sin(w*t+phi));
          }else if(this.motion.people){
            const people=this.motion.people,pos=d.mocap_pos;
            for(let k=0;k<people.length;k++){
              people[k].advance(this.motionTicks,d.qpos,d.qvel);
              pos[3*k]=people[k].x;
              pos[3*k+1]=people[k].y;
            }
          }else{
            moversAt(this.motion,this.motionTicks*.002).forEach(({x,y,z},k)=>d.mocap_pos.set([x,y,z],3*k));
          }
        }
        this.checkBarriers();
        const acc=mul(d.xmat.subarray(9*this.base),d.sensordata);
        this.ax+=acc[0]*.002;
        this.ay+=acc[1]*.002;
        if(this.sense){
          this.sense.position[0]+=this.ax*.002;
          this.sense.position[1]+=this.ay*.002;
        }
      }
    }
    M.mj_forward(m,d);
    if(this.motion)this.checkBarriers();
    this.tick++;
    if(!Number.isFinite(d.time) || Math.abs(d.time-this.tick*.02)>1e-7 || !d.qvel.every(Number.isFinite))
      throw Error('MuJoCo integration error');
    this.estimate();
    this.stairs?.tick();
    return this.state();
  }

  checkBarriers(){
    const d=this.d;
    if(this.barriers.size && !this.obstacleHit && d.ncon){
      // Catch even brief contacts between control ticks. This is an
      // evaluation signal only and is never fed to the avoidance policy.
      const contacts=d.contact;
      for(let j=0;j<d.ncon;j++){
        const c=contacts.get(j);
        const allowed=(c.geom1===this.wheelSurface&&this.wheels.includes(c.geom2))||
                      (c.geom2===this.wheelSurface&&this.wheels.includes(c.geom1));
        if(allowed)this.wheelContact=true;
        else this.obstacleHit ||= this.barriers.has(c.geom1)||this.barriers.has(c.geom2);
        c.delete();
      }
      contacts.delete();
    }
  }

  estimate(){
    const {M,m,d}=this, yaw=this.yaw, c=Math.cos(yaw),s=Math.sin(yaw);
    this.speed=c*this.ax+s*this.ay;
    const speeds=this.wheels.map(i=>{
      const rim=slice(d.geom_xpos,3*i);
      rim[2]-=.087;
      M.mj_jac(m,d,this.jac,null,rim,m.geom_bodyid[i]);
      const J=this.jac.GetView(), v=d.qvel;
      let speed=0;
      for(let j=3;j<22;j++) speed-=(c*J[j]+s*J[j+m.nv])*v[j];
      return speed;
    });
    this.axleV=[(speeds[0]+speeds[1])*.5,(speeds[2]+speeds[3])*.5];
    speeds.sort((a,b)=>a-b);
    this.v+=clamp(.5*(speeds[1]+speeds[2])-this.v,.11);
  }

  // Read only wheel load and encoder FK in the gravity frame, never the name,
  // pose or surface type of the object on the other side of a contact.
  wheelFeedback(){
    const {M,m,d,wheels,contactForce}=this;
    const force=[0,0,0,0],base=d.xpos[3*this.base+2];
    const height=wheels.map(w=>d.geom_xpos[3*w+2]-base+.3593);
    const contacts=d.contact;
    try {
      for(let i=0;i<d.ncon;i++){
        const c=contacts.get(i);
        try {
          if(c.efc_address<0)continue;
          const a=wheels.indexOf(c.geom1),b=wheels.indexOf(c.geom2);
          if(a<0&&b<0)continue;
          M.mj_contactForce(m,d,i,contactForce);
          const f=contactForce.GetView(),r=c.frame;
          // MuJoCo reports force on geom2 in the local contact frame.
          const fz=f[0]*r[2]+f[1]*r[5]+f[2]*r[8];
          if(b>=0)force[b]+=Math.max(0,fz);
          if(a>=0)force[a]+=Math.max(0,-fz);
        } finally {c.delete()}
      }
    } finally {contacts.delete()}
    return {force,height};
  }

  get lateralSpeed(){
    const r=this.rot;
    return (r[1]*this.ax+r[4]*this.ay)/Math.max(.25,Math.hypot(r[1],r[4]));
  }
  get rot(){return this.d.xmat.subarray(9*this.base,9*this.base+9);}
  get yaw(){return Math.atan2(this.rot[3],this.rot[0]);}
  get pitch(){return Math.atan2(-this.rot[6],Math.hypot(this.rot[0],this.rot[3]));}
  get roll(){return Math.atan2(this.rot[7],this.rot[8]);}

  state(){
    const {M,d}=this, bodies={};
    this.names.forEach((name,i)=>{bodies[name]={pos:slice(d.xpos,3*i),quat:slice(d.xquat,4*i,4)};});
    const geoms=this.geometry.map((g,i)=>{
      M.mju_mat2Quat(this.quat,d.geom_xmat.subarray(9*i,9*i+9));
      return {...g,pos:slice(d.geom_xpos,3*i),quat:Array.from(this.quat.GetView())};
    });
    const [x,y,z]=bodies.base_link.pos,[vx,vy,vz]=d.qvel;
    const rocks=Array.from({length:this.rockCount},(_,i)=>({
      pos:slice(d.qpos,23+7*i),quat:slice(d.qpos,26+7*i,4)
    }));
    return {tick:this.tick,time:d.time,rocks,x,y,z,vx,vy,vz,gyro:slice(d.qvel,3),roll:this.roll,
            pitch:this.pitch,yaw:this.yaw,speed:this.speed,qpos:Array.from(d.qpos),qvel:Array.from(d.qvel),
            bodies,geoms};
  }

  initDepth(wide){
    // Rectified optical Z. Y points left and image rows point down.
    const rays=this.rays=[];
    this.cos=[];
    // Keep the slalom and mixed runs on the same nine azimuths, even
    // if a validation variant removes the physical obstacles.
    // The four-leg policy observes a full-width 40 x 120 depth frame.
    const columns=wide==='quad'?Array.from({length:40},(_,i)=>16*i):wide
      ?[96,152,208,264,320,376,432,488,544]:[208,264,320,376,432];
    for(const u of columns){
      for(let v=3;v<480;v+=4) {
        const y=(319.2182922363281-u)/385.240478515625;
        const z=(236.77352905273438-v)/385.240478515625;
        const c=1/Math.hypot(1,y,z);
        this.cos.push(c);
        rays.push([c,c*y,c*z]);
      }
    }
    this.ids=new this.M.IntBuffer(rays.length);
    this.dist=new this.M.DoubleBuffer(rays.length);
    this.normals=new this.M.DoubleBuffer(3*rays.length);
  }

  depth(){
    const {M,m,d,rays}=this;
    const origin=slice(d.xpos,3*this.cam), R=d.xmat.subarray(9*this.cam);
    // Reuse a packed direction buffer. Even the largest camera needs one
    // MuJoCo multi-ray query per frame, without thousands of temporary arrays.
    const dirs=this.directions??=new Float64Array(3*rays.length);
    for(let i=0;i<rays.length;i++){
      const v=rays[i],k=3*i;
      dirs[k]=R[0]*v[0]+R[1]*v[1]+R[2]*v[2];
      dirs[k+1]=R[3]*v[0]+R[4]*v[1]+R[5]*v[2];
      dirs[k+2]=R[6]*v[0]+R[7]*v[1]+R[8]*v[2];
    }
    M.mj_multiRay(m,d,origin,dirs,[1,0,0,1,1,0],true,-1,this.ids,this.dist,this.normals,rays.length,8);
    const distances=this.dist.GetView(), points=[];
    const c=Math.cos(this.yaw),s=Math.sin(this.yaw);
    const offset=mul(this.rot,[.4075,0,.1]);
    for(let i=0;i<rays.length;i++){
      const z=Math.round(distances[i]*this.cos[i]*1000)/1000;
      if(!(z>=.18 && z<=5))continue;
      const t=z/this.cos[i];
      const x=offset[0]+t*dirs[3*i], y=offset[1]+t*dirs[3*i+1];
      points.push([c*x+s*y,c*y-s*x,offset[2]+t*dirs[3*i+2]]);
    }
    return points;
  }

  // Levelled virtual sensor, 40 cm aft and 12.5 cm below the body origin.
  // Scene-only ray mask. Never use object positions, labels or contact flags.
  rearDepth(){
    const {M,m,d,yaw}=this;
    const origin=[d.qpos[0]-.40*Math.cos(yaw),d.qpos[1]-.40*Math.sin(yaw),d.qpos[2]-.125];
    const groups=[1,0,0,0,0,0],direction=[0,0,0],ranges=[];
    for(let deg=100;deg<=260;deg+=5){
      const angle=yaw+deg*Math.PI/180;
      direction[0]=Math.cos(angle);
      direction[1]=Math.sin(angle);
      const z=M.mj_ray(m,d,origin,direction,groups,true,-1,this.ids,this.normals);
      ranges.push(z>=0&&z<3?Math.round(1000*z)/1000:3);
    }
    return ranges;
  }

  observe(cmd=0){
    const v=this.d.qvel;
    const body=[cmd,this.v,cmd-this.v,this.pitch*10,v[4]*.3,
                (v[9]+v[13]+v[17]+v[21])/60,this.last[3]*(this.wheelScale/20),this.last[11]*(this.wheelScale/20)];
    return {body,speed:this.speed,gravity:Array.from(this.rot.subarray(6),x=>-x),
            depth:this.tick%5===0 ? this.depth() : null};
  }

  dispose(){
    for(const k of ['normals','ids','dist','contactForce','quat','jac','d','m']){
      this[k]?.delete();
      this[k]=null;
    }
  }
}
