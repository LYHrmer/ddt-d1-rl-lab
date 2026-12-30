// Fixed-time counterpart to jump_control.py. The rail estimate comes from
// optical ranges only. Geometry/contact IDs stay inside the simulator.
import {jumpVision} from './jump_vision.js?v=acec2f4ad3a3';
import {stepDelta} from './jump_step.js?v=acec2f4ad3a3';
function median(values){
  values.sort((a,b)=>a-b);
  return (values[Math.floor((values.length-1)/2)]+values[Math.floor(values.length/2)])/2;
}
export class Crossing {
  constructor(weights,globalRoute=false){
    this.w=weights;
    this.globalRoute=globalRoute;
    this.reset();
  }
  reset(){
    this.compliance=null;
    this.load=0;
    this.light=0;
    this.gains=this.w.gains;
    this.centre=this.direction=this.startY=null;
    this.confirmed=this.released=false;
    this.stamp=-1;
    this.dx=0;
    this.frames=[];
    this.phase='';
    this.view=this.skill=this.frame=this.trigger=null;
    this.ticks=0;
  }
  odometry(sim){
    const x=(sim.sense?.position??sim.d.qpos)[0];
    if(!this.globalRoute)return [x,1];
    const r=sim.rot;
    // Project onto the signed corridor normal, ignoring pitch.
    return [this.direction*x,this.direction*r[0]/Math.max(1e-9,Math.hypot(r[0],r[3]))];
  }
  capture(sim){
    if(this.globalRoute&&this.direction==null)return;
    if(this.stamp===sim.tick)return;
    this.stamp=sim.tick;
    const view=jumpVision(sim,this.globalRoute||!!this.deskew);
    if(!view){this.view=null;return}
    const [x,alignment]=this.odometry(sim);
    this.frames.push({station:view.distance*alignment+x,depth:view.depth,view});
    this.frames=this.frames.slice(-5);
    this.centre=median(this.frames.map(v=>v.station));
    this.view={...view,distance:(this.centre-x)/alignment,depth:median(this.frames.map(v=>v.depth))};
    if(this.globalRoute||this.deskew)for(const f of this.frames)
      if(Math.abs(f.station-this.centre)<.05&&Math.abs(f.view.height-view.height)<.008)
        this.view.width=Math.max(this.view.width,f.view.width);
  }
  abort(){
    this.phase='aborted';
    this.frame=null;
    return [0,0,0];
  }
  update(sim,request,x,y,yaw){
    if(this.globalRoute){
      if(!request)this.released=true;
      // Restart at a fresh scan, never on a continuously held, vetoed skill.
      if(request==='scan'&&(!this.phase||this.phase==='done'||(this.phase==='aborted'&&this.released))){
        this.reset();
        this.direction=sim.rot[0]>=0?1:-1;
        this.startY=(sim.sense?.position??sim.d.qpos)[1];
      }
      if(request&&request!=='detour'&&this.frame==null&&this.phase!=='done'&&this.phase!=='aborted'){
        if(this.direction==null||this.direction*sim.rot[0]<.98||
           (!['step','roll'].includes(this.phase)&&Math.abs(sim.rot[3])>.045)||
           Math.abs((sim.sense?.position??sim.d.qpos)[1]-this.startY)>.13)return this.abort();
      }
    }
    if(this.phase==='scan'&&request==='detour'){
      this.phase='done';this.skill='detour';return [x,y,yaw];
    }
    if(this.phase==='done'||this.phase==='aborted')return request?[0,0,0]:[x,y,yaw];
    if(!request||x<=0||y||yaw){
      if(this.phase)this.abort();
      return [x,y,yaw];
    }
    if(!this.skill){
      if(this.ticks%5===0)this.capture(sim);
      this.phase='scan';this.ticks++;
      if(request==='scan')return this.ticks<=32?[x,0,0]:this.abort();
      if(this.ticks<=20||this.view?.landing!=='clear')return this.abort();
      this.skill=request;
    }
    if(this.skill!==request)return this.abort();
    const [station,alignment]=this.odometry(sim);
    this.dx=(this.centre-station)/alignment;
    if(!this.globalRoute&&this.frame==null&&(Math.abs((sim.sense?.position??sim.d.qpos)[1])>.09||sim.rot[0]<.98))return this.abort();
    if(request==='roll'||request==='step'){
      this.phase=this.dx<-.82?'done':request;
      return [.8,0,0];
    }
    const manual=request==='manual',w=this.w,pace=manual?1.2:w.runupMps;
    if(this.frame==null){
      if(this.dx<1.1&&!manual&&!this.confirmed){
        const latest=jumpVision(sim,this.globalRoute||!!this.deskew);
        if(!latest||latest.landing!=='clear'||Math.abs(latest.distance-this.dx)>.04||
           Math.abs(latest.height-this.view.height)>.015||
           Math.abs(latest.depth-this.view.depth)>.035)return this.abort();
        this.confirmed=true;
      }
      const threshold=manual?.74:w.triggerM+w.triggerSlope*(sim.speed-pace);
      if(this.dx>threshold){this.phase='runup';return [pace,0,0]}
      if(this.dx<threshold-.047||Math.abs(sim.speed-pace)>.105||sim.rot[8]<.997)return this.abort();
      this.frame=0;this.trigger=[this.dx,sim.speed];
      if(!manual&&w.loaded){
        const q=sim.d.qpos,angle=.25*(q[9]+q[13]+q[17]+q[21]);
        this.load=Math.max(0,Math.min(1,(-1.5385-angle)/.004));
        this.light=w.light?Math.max(0,Math.min(1,(angle+1.5365)/.0035)):0;
        if(this.light)this.gains=w.gains.map((v,i)=>v+this.light*(w.lightGains[i]-v));
      }
    }else this.frame++;
    if(this.frame>=50){this.phase='done';this.frame=null;return [x,y,yaw]}
    const ends=manual?[14,19,29,50]:w.ends;
    this.phase=['crouch','push','tuck','land'][ends.findIndex(e=>this.frame<e)];
    return [pace,0,0];
  }
  absorb(pitch,rate,action){
    const i=this.frame;
    if(!this.w.impact||i==null||i<31||i>=49)return action;
    const clip=(v,s)=>Math.max(-s,Math.min(s,v));
    if(i===31){
      const [a,b]=this.w.impact,t=Math.min(1,Math.max(0,(pitch+.045*rate-.049)/.029));
      this.compliance=a.map((v,j)=>v+t*(b[j]-v));
    }
    const x=this.compliance,fade=Math.min(1,(49-i)/5);
    const k=5*(i<34?0:i<36?1:i<38?2:i<41?3:4);
    const damping=clip(rate*x[25+(i<35?0:i<39?1:2)],.06);
    const legs=Array.from(action.legs);
    for(let j=0;j<4;j++){
      const a=j<2?k:k+2;
      legs[3*j+1]=clip(legs[3*j+1]+fade*x[a],.25);
      legs[3*j+2]=clip(legs[3*j+2]+fade*(x[a+1]+(j<2?damping:-damping)),.40);
    }
    return {...action,base:clip(action.base+fade*x[k+4],1),legs};
  }
  override(action){
    if(this.phase==='step')return {...action,legs:null,delta:stepDelta(this.dx,.8)};
    if(this.frame==null)return action;
    if(this.skill==='manual')return {jumpFrame:this.frame};
    if(this.w.version==='D1-power-1'){
      const row=this.w.frames[this.frame];
      const mix=this.load||this.light,other=this.light?this.w.light:this.w.loaded;
      const [base,a,b,c,d,e,f,g,h]=mix?row.map((v,j)=>v+mix*(other[this.frame][j]-v)):row;
      return {base,legs:[0,a,b,0,c,d,0,e,f,0,g,h]};
    }
    const [a,b,c,d,base]=this.w.frames[this.frame];
    return {base,legs:[0,a,b,0,a,b,0,c,d,0,c,d]};
  }
}
