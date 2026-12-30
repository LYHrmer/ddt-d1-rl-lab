// Estimated longitudinal slip from loaded wheel odometry and inertial velocity.
// No simulator state, course parameters or friction data enter the controller.
import {Grip} from './grip_policy.js?v=0e17ab2a2d74';

const clip=x=>Math.min(1,Math.max(0,x));
export class Online extends Grip {
  constructor(params){
    super(params);
    this.reset();
  }
  reset(){
    this.risk=this.confidence=this.filtered=this.previousPeak=0;
  }
  sense(axle,force,velocity,excursion){
    let peak=0,confidence=0;
    for(let i=0;i<2;i++){
      const a=force[i*2],b=force[i*2+1];
      const c=clip((Math.min(a,b)-18)/25)*clip((350-Math.max(a,b))/90);
      confidence=Math.max(confidence,c);
      peak=Math.max(peak,c*clip((axle[i]-velocity-.005-.13*excursion)/(.025+.24*excursion)));
    }
    this.confidence=confidence;
    this.integrate(peak);
    this.risk=Math.max(this.risk*(confidence>0?.997:.995),this.filtered);
    return this.risk;
  }
  integrate(peak,alpha=.49,sensitivity=1.3){
    // The light gait has brief tyre recontacts. Require two loaded samples
    // before raising the estimate and keep a softer decay than the rise.
    const evidence=clip(sensitivity*Math.min(peak,this.previousPeak));
    this.previousPeak=peak;
    this.filtered=(1-alpha)*this.filtered+alpha*evidence;
  }
  step(obs,surface,d,axle,force){
    if(obs.body[0]<=0){
      this.reset();
      return d;
    }
    const exc=clip(Math.max(Math.abs(d[1]),Math.abs(d[4]))*5+Math.abs(obs.body[3])*.35);
    const risk=this.sense(axle,force,obs.speed,exc);
    const gain=clip((risk-.18)*5);
    if(!gain)return d;
    const adjusted=this.residual(obs,surface,d);
    return adjusted===d||gain===1?adjusted:d.map((x,i)=>x+gain*(adjusted[i]-x));
  }
}

// Environment hook only. MuJoCo combines the two ends by taking the larger
// sliding coefficient, so make the wheel side authoritative on this course.
export function surfaceMu(x,mode='smooth',low=.38,high=.72,offset=0){
  const p=x-offset;
  if(mode==='patch')return p>=1.46&&p<2.76?low:high;
  if(mode!=='smooth')throw Error('Unknown grip profile');
  const t=clip((p-.92)/1.04);
  return high+(low-high)*t*t*(3-2*t);
}
export function applyRoad(sim,mode='smooth',low=.38,high=.72,offset=0){
  const {m,d,wheels}=sim;
  for(let i=0;i<m.ngeom;i++)if(m.geom_bodyid[i]===0)m.geom_friction[3*i]=.05;
  for(const w of wheels)m.geom_friction[3*w]=surfaceMu(d.geom_xpos[3*w],mode,low,high,offset);
}

// Predict the front share of total vertical reaction one servo tick ahead.
// Use the queued command, because the actuators have a one-tick delay.
export class Load extends Online {
  constructor(params){
    super(params);
    this.loadControl=params.loadControl;
    this.loadEstimator=params.loadEstimator;
    this.stallControl=params.stallControl;
    this.stallSpeed=params.stallSpeed??.105;
    this.minRise=params.minRise??.072;
    this.ramp=params.ramp??.006;
    if(![10,14].includes(this.loadControl?.length)||!this.loadControl.every(Number.isFinite)||
       this.loadEstimator?.length!==14||!this.loadEstimator.every(Number.isFinite))
      throw Error('Invalid predictive load policy');
  }
  reset(){
    super.reset();
    this.frontShare=this.share=.5;
    this.queue=[0,0,0,0,0,0];
    this.pulse=0;
  }
  step(obs,surface,d,axle,force){
    const a=this.adjust(obs,surface,d,axle,force);
    if(!this.stallControl||obs.body[0]<=0||obs.body[0]>=.60)return a;
    // Near a stall the position-indexed gait can stop in mid-flexion.
    // Complete the transfer in time and let the regular pose regain control.
    if(!this.pulse&&obs.speed<this.stallSpeed&&a[1]<-.20&&a[3]>.02&&surface.faces.some(
      e=>e.n>=2&&e.h>this.minRise&&Math.abs(e.x-surface.x)<.40))this.pulse=1;
    if(!this.pulse)return a;
    const [fh,fk,rh,rk,decay]=this.stallControl;
    const offset=[fh,fk,0,rh,rk,0],cap=[.25,.4,5,.25,.4,5];
    this.queue=a.map((v,j)=>Math.min(cap[j],Math.max(-cap[j],v+this.pulse*offset[j])));
    this.pulse*=decay;
    if(this.pulse<.02)this.pulse=0;
    return this.queue;
  }
  adjust(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    if(obs.body[0]<=0)return a;
    const front=force[0]+force[1], rear=force[2]+force[3];
    const s=front+rear>=30?front/(front+rear):.5;
    const q=this.queue,b=obs.body;
    const x=[1,s-.5,this.share-.5,clip(front/480),clip(rear/480),b[3]*.4,b[4],
      b[1]-obs.speed,q[0]*4,q[1]*2.5,q[3]*4,q[4]*2.5,q[2]*.2,q[5]*.2];
    this.features=x;
    this.share=s;
    this.frontShare=clip(x.reduce((v,u,i)=>v+u*this.loadEstimator[i],0));
    const slow=clip((.60-b[0])/.05);
    if(!slow)return this.queue=a;
    // Gradual blending at the same crossover used by the light gait.
    const w=this.loadControl,t=2*this.frontShare-1;
    let f=0,r=0;
    for(const e of surface.faces){
      if(e.n<2)continue;
      const h=clip((e.h-this.minRise)/this.ramp),dx=e.x-surface.x;
      if(!h)continue;
      if(e.trigger && !e.loadPlan && w.length>10){
        // Adjust a confirmed edge once before swing, without changing the
        // range measurement. Separate entry from overlapping swing phases.
        const overlap=surface.faces.some(p=>p.n>=2 && p.x<e.x && e.x-p.x<.46);
        const lead=overlap?w.slice(10,12):w.slice(12,14);
        for(let j=0;j<2;j++)e.trigger[j]=Math.max(.06,Math.min(.30,e.trigger[j]+h*slow*lead[j]));
        e.loadPlan=true;
      }
      f=Math.max(f,h*(1-Math.abs(dx-.268)/.119));
      r=Math.max(r,h*(1-Math.abs(dx+.045)/.115));
    }
    if(!(f||r))return this.queue=a;
    const delta=[f*w[0],f*(w[1]+t*w[2]),r*(w[3]+t*w[4]),
      r*w[5],r*(w[6]-t*w[7]),f*(w[8]-t*w[9])];
    const cap=[.25,.40,5,.25,.40,5];
    return this.queue=a.map((v,i)=>Math.max(-cap[i],Math.min(cap[i],v+slow*delta[i])));
  }
}

// A continuous estimate of the front axle load-share innovation.
export class Adaptive extends Load {
  constructor(params){
    super(params);
    this.adapt=params.adapt;
    if(this.adapt?.length!==14||!this.adapt.every(Number.isFinite))throw Error('Invalid load adaptation');
  }
  reset(){
    super.reset();
    this.uncertainty=0;
  }
  liveWeight(){
    return clip(this.uncertainty*2.5);
  }
  step(obs,surface,d,axle,force){
    const prev=this.frontShare;
    const a=super.step(obs,surface,d,axle,force);
    if(obs.body[0]<=0)return a;
    const use=sumForce(force)>30;
    this.uncertainty=.74*this.uncertainty+.26*(use?Math.abs(this.share-prev):1);
    const slow=clip((.60-obs.body[0])/.05);
    if(!slow)return a;
    const p=this.adapt;
    let f=0,r=0,y=0;
    // Estimate contact phase from the tracked depth discontinuities.
    for(const e of surface.faces){
      if(e.n<2)continue;
      const h=clip((e.h-.072)/.006),dx=e.x-surface.x;
      if(!h)continue;
      f=Math.max(f,h*(1-Math.abs(dx-.27)/.107));
      r=Math.max(r,h*(1-Math.abs(dx+.038)/.115));
      y=Math.max(y,h*(1-Math.abs(dx+.16)/.085));
    }
    if(!(f||r||y))return a;
    const u=this.liveWeight(),load=(1-u)*(this.frontShare-.5)+u*(this.share-.5);
    const v=Math.min(1,Math.max(-1,(obs.body[0]-.52)*14));
    const err=clip((obs.body[0]-obs.speed)*3);
    const dlt=[f*(p[0]+u*p[6]),f*(p[1]+load*p[7]),
      r*(p[2]+p[8]*err),r*(p[3]+v*p[9]),r*(p[4]+p[10]*u)+p[11]*y,
      f*(p[5]+err*p[12])+p[13]*y];
    const cap=[.25,.4,5,.25,.4,5];
    return this.queue=a.map((v,j)=>Math.min(cap[j],Math.max(-cap[j],v+slow*dlt[j])));
  }
}
function sumForce(f){return f[0]+f[1]+f[2]+f[3]}

// Blend action residuals using a filtered drop in requested speed and the
// predicted fore/aft load split. Retime overlapping swings at confirmed edges.
export class Wide extends Adaptive {
  constructor(params){
    super(params);
    this.transfer=params.transfer;
    this.timing=params.timing;
    if(this.transfer?.length!==12||!this.transfer.every(Number.isFinite)||
       this.timing?.length!==4||!this.timing.every(Number.isFinite))
      throw Error('Invalid deceleration policy');
  }
  reset(){
    super.reset();
    this.shift=this.gain=this.braking=0;
    this.command=null;
  }
  step(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    const cmd=obs.body[0];
    if(cmd<=0)return a;
    // A 20 ms tick and 0.10 m/s² define unit command deceleration.
    // Retain its effect through a brief transfer after the ramp finishes.
    const decel=clip(((this.command??cmd)-cmd)/.002);
    this.command=cmd;
    this.braking=Math.max(.955*this.braking,.71*this.braking+.29*decel);
    this.gain=0;
    let front=0,rear=0;
    for(const e of surface.faces){
      if(e.n<2)continue;
      const h=clip((e.h-.072)/.006),dx=e.x-surface.x;
      if(!h)continue;
      // Correct a planned approach once, before the paired swing. The
      // camera measurement stays immutable. A replan creates a new trigger.
      if(e.trigger&&e.trigger!==e.widePlan&&dx>.40){
        const p=this.timing;
        const overlap=surface.faces.some(x=>x.n>=2&&x.x<e.x&&e.x-x.x<.43);
        if(overlap){
          const v=clip((.64-cmd)/.06)*clip((this.risk-.055)*7),q=clip((cmd-.45)/.15);
          this.shift=Math.max(this.shift,h*v);
          for(let j=0;j<2;j++){
            const lead=(1-q)*p[j]+q*p[j+2];
            e.trigger[j]=Math.max(.06,Math.min(.30,e.trigger[j]+h*v*lead));
          }
        }
        e.widePlan=e.trigger;
      }
      front=Math.max(front,h*(1-Math.abs(dx-.299)/.13));
      rear=Math.max(rear,h*(1-Math.abs(dx+.021)/.133));
    }
    if(!(front||rear))return a;
    const u=this.liveWeight();
    const load=(1-u)*this.frontShare+u*this.share;
    const bias=load*2-1,err=clip((cmd-obs.speed)*3);
    const p=this.transfer,brake=this.braking;
    const v=[front*(p[0]+bias*p[6]),front*(p[1]+bias*p[7]),rear*(p[2]+err*p[8]),
      rear*(p[3]-bias*p[9]),rear*(p[4]-bias*p[10]),front*(p[5]+err*p[11])];
    this.gain=brake*Math.max(front,rear);
    if(!this.gain)return a;
    const cap=[.25,.4,5,.25,.4,5];
    return this.queue=a.map((x,i)=>Math.max(-cap[i],Math.min(cap[i],x+brake*v[i])));
  }
}

// Apply a common latent command to swing timing, support and wheel drive.
// The deceleration state comes from successive requests, not a trial timer.
export class Joint extends Wide {
  constructor(params){
    super(params);
    this.joint=params.joint;
    if(this.joint?.length!==16||!this.joint.every(Number.isFinite))
      throw Error('Invalid joint transfer policy');
  }
  reset(){
    super.reset();
    this.phase=this.wheel=0;
  }
  step(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    this.phase=this.wheel=0;
    if(!this.braking||obs.body[0]<=0)return a;
    const p=this.joint,g=this.braking;
    const z=this.liveWeight();
    const load=2*((1-z)*this.frontShare+z*this.share)-1;
    const err=2*clip(.5+2*(obs.body[0]-obs.speed))-1;
    let front=0,rear=0;
    for(const e of surface.faces){
      if(e.n<2)continue;
      const h=clip((e.h-.072)/.006),dx=e.x-surface.x;
      if(!h)continue;
      // Take a single decision per axle, before its own lift window closes.
      if(e.trigger){
        if(e.swingRef!==e.trigger){
          e.swingRef=e.trigger;
          e.retimed=[false,false];
        }
        for(let i=0;i<2;i++){
          if(e.retimed[i]||dx<(.25-.39*i))continue;
          e.retimed[i]=true;
          const proposal=p[i]+load*p[2+i];
          const old=e.trigger[i];
          e.trigger[i]=Math.max(.06,Math.min(.30,old+h*g*proposal));
          if(!i)this.phase=e.trigger[i]-old;
        }
      }
      front=Math.max(front,h*(1-Math.abs(dx-.285)/.15));
      rear=Math.max(rear,h*(1-Math.abs(dx+.045)/.145));
    }
    if(!(front||rear))return a;
    const b=[front*(p[4]+load*p[10]),front*(p[5]+load*p[11]),rear*(p[6]+err*p[12]),
      rear*(p[7]-load*p[13]),rear*(p[8]-load*p[14]),front*(p[9]+err*p[15])];
    const cap=[.25,.4,5,.25,.4,5];
    this.queue=a.map((v,i)=>Math.min(cap[i],Math.max(-cap[i],v+g*b[i])));
    this.wheel=Math.max(Math.abs(a[2]-this.queue[2]),Math.abs(a[5]-this.queue[5]));
    return this.queue;
  }
}

// Continuous traction reserve during a commanded slowdown. The policy has no
// access to the test schedule or surface parameters. Carry load across brief
// unloading events and blend propulsion across a change in supporting axle.
export class Reserve extends Joint {
  constructor(params){
    super(params);
    this.reserve=params.reserve;
    if(this.reserve?.length!==16||!this.reserve.every(Number.isFinite))
      throw Error('Invalid support continuity policy');
  }
  reset(){
    super.reset();
    this.handoff=0;
    this.deficit=0;
    this.correction=[0,0,0,0,0,0];
    this.reserveWheel=0;
  }
  step(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    this.reserveWheel=0;
    if(obs.body[0]<=0)return a;
    const z=this.liveWeight(),share=(1-z)*this.frontShare+z*this.share;
    const b=this.handoff=.68*this.handoff+.32*(2*share-1);
    const e=this.deficit=.64*this.deficit+.36*(2*clip(.5+2*(obs.body[0]-obs.speed))-1);
    if(!this.braking)return a;
    let front=0,rear=0;
    for(const p of surface.faces){
      if(p.n<2)continue;
      const h=clip((p.h-.072)/.006),dx=p.x-surface.x;
      front=Math.max(front,h*(1-Math.abs(dx-.25)/.16));
      rear=Math.max(rear,h*(1-Math.abs(dx+.075)/.16));
    }
    const w=this.reserve, g=this.braking, both=Math.max(front,rear);
    const f=front*g,r=rear*g,drive=both*g;
    const v=[f*(w[0]+b*w[6]),f*(w[1]+b*w[7]),
      r*w[2]+drive*(w[8]*e+w[9]*b+w[10]*e*b),
      r*(w[3]-b*w[11]),r*(w[4]-b*w[12]),
      f*w[5]+drive*(w[13]*e-w[14]*b-w[15]*e*b)];
    const cap=[.25,.40,5,.25,.40,5];
    this.queue=a.map((x,i)=>{
      const y=this.correction[i]=.48*this.correction[i]+.52*v[i];
      return Math.min(cap[i],Math.max(-cap[i],x+y));
    });
    this.reserveWheel=Math.max(Math.abs(a[2]-this.queue[2]),Math.abs(a[5]-this.queue[5]));
    this.wheel=Math.max(this.wheel,this.reserveWheel);
    return this.queue;
  }
}

// Jointly learn load-dependent propulsion, tracking and pitch recovery.
// Use cues available to a driver approaching the edge. Contact feedback and
// predicted load are already filtered by Reserve. No friction or ramp lookup.
export class Axle extends Reserve {
  constructor(params){
    super(params);
    this.axleControl=params.axle;
    if(this.axleControl?.length!==16||!this.axleControl.every(Number.isFinite))
      throw Error('Invalid axle recovery policy');
  }
  reset(){
    super.reset();
    this.distribution=0;
    this.pitchRisk=0;
  }
  step(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    this.distribution=this.pitchRisk=0;
    if(!this.braking||obs.body[0]<=0)return a;
    let front=0,rear=0;
    for(const p of surface.faces){
      if(p.n<2)continue;
      const h=clip((p.h-.072)/.006),x=p.x-surface.x;
      front=Math.max(front,h*(1-Math.abs(x-.312)/.127));
      rear=Math.max(rear,h*(1-Math.abs(x+.008)/.122));
    }
    if(!(front||rear))return a;
    const w=this.axleControl, b=this.handoff, e=this.deficit;
    const g=this.braking, f=front*g, r=rear*g, z=Math.max(f,r);
    const lean=2*clip(.5-(obs.body[3]+1.6*obs.body[4]+1.8)*.32)-1;
    this.pitchRisk=lean;
    const slip=2*clip(.5+(axle[0]-axle[1])*.6)-1;
    const reassign=this.distribution=z*(w[12]*Math.max(0,a[2]-3.5)+w[13]*slip-w[14]*b);
    const v=[f*(w[0]+w[6]*b),f*(w[1]+w[7]*lean),
      r*w[2]+z*(w[8]*e+w[15]*lean)-reassign,
      r*(w[3]-w[9]*b),r*(w[4]-w[10]*lean),
      f*w[5]+z*(w[11]*e-w[15]*lean)+reassign];
    const cap=[.25,.4,5,.25,.4,5];
    this.queue=a.map((x,i)=>Math.min(cap[i],Math.max(-cap[i],x+v[i])));
    this.wheel=Math.max(this.wheel,Math.abs(a[2]-this.queue[2]),Math.abs(a[5]-this.queue[5]));
    return this.queue;
  }
}

// Share signed propulsion headroom while the legs recover their pitch.
// Both axle requests are updated from the same pre-transfer command.
export class Margin extends Axle {
  constructor(params){
    super(params);
    this.marginPolicy=params.margin;
    this.marginAlt=params.marginAlt;
    this.marginTree=params.marginTree;
    for(const w of this.marginTree?[this.marginPolicy,this.marginAlt]:[this.marginPolicy])
      if(w?.length!==18||!w.every(Number.isFinite))throw Error('Invalid signed wheel reserve policy');
  }
  reset(){
    super.reset();
    this.marginEntry=null;
    this.marginChoice=0;
  }
  step(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    if(!this.braking||obs.body[0]<=0)return a;
    let f=0,r=0;
    for(const p of surface.faces){
      if(p.n<2)continue;
      const h=clip((p.h-.072)/.006)*this.braking,dx=p.x-surface.x;
      f=Math.max(f,h*(1-Math.abs(dx-.32)/.17));
      r=Math.max(r,h*(1-Math.abs(dx+.018)/.156));
    }
    const g=Math.max(f,r);
    if(!g)return a;
    const err=2*clip(.5+2*(obs.body[0]-obs.speed))-1;
    const e=.54*err+.46*this.deficit;
    const tilt=2*clip(.5-(obs.body[3]+2.9*obs.body[4]+1.68)*.305)-1;
    const b=this.handoff;
    // A single response is chosen at the first visible braking event,
    // before any new action. Coefficients are then applied at 50 Hz.
    if(!this.marginEntry){
      const x=this.marginEntry=[e,obs.speed,obs.body[3],obs.body[4],tilt,b,this.risk,
        axle[0]-obs.speed,axle[1]-obs.speed,this.braking,a[2],a[5],f,r,this.share,err];
      let t=this.marginTree;
      while(t&&t.mode==null)t=x[t.feature]<=t.cut?t.left:t.right;
      this.marginChoice=t?.mode??1;
    }
    if(!this.marginChoice)return a;
    const w=this.marginChoice===2?this.marginAlt:this.marginPolicy;
    const v=[f*(w[0]+w[6]*e),f*(w[1]+w[7]*tilt+w[8]*e*tilt),
             g*(w[12]*e+w[14]*tilt)+r*w[2],
             r*(w[3]+w[9]*e),r*(w[4]-w[10]*tilt+w[11]*e*tilt),
             g*(w[13]*e+w[15]*tilt)+f*w[5]];
    // Transfer excess to the other axle only if it has room in that
    // direction. A braking request can also consume the full correction.
    const excess=(x,y)=>Math.sign(x)*Math.max(0,Math.abs(x)-3.3)*clip((5-Math.sign(x)*y)/1.7);
    const u=a[2]+v[2],z=a[5]+v[5];
    const shift=g*(w[16]*(1-b)*excess(u,z)-w[17]*(1+b)*excess(z,u));
    v[2]-=shift;v[5]+=shift;
    const cap=[.25,.4,5,.25,.4,5];
    this.queue=a.map((x,i)=>Math.min(cap[i],Math.max(-cap[i],x+v[i])));
    this.wheel=Math.max(this.wheel,Math.abs(a[2]-this.queue[2]),Math.abs(a[5]-this.queue[5]));
    return this.queue;
  }
}

// Keep the signed wheel response but remove the last layer's hip/knee terms.
// This mask applies equally to both alternatives of the previous selector.
const wheelsOnly=w=>w?.map((v,i)=>i===2||i===5||i>=12?v:0);
export class Phase extends Margin {
  constructor(params){
    super({...params,margin:wheelsOnly(params.margin),marginAlt:wheelsOnly(params.marginAlt)});
    this.phasePolicy=params.phase;
    this.phaseAlt=params.phaseAlt;
    this.phaseTree=params.phaseTree;
    for(const w of this.phaseTree?[this.phasePolicy,this.phaseAlt]:[this.phasePolicy])
      if(w?.length!==16||!w.every(Number.isFinite))throw Error('Invalid contact phase policy');
  }
  get phaseRisk(){return this.phaseWindow?this.previewRisk:0}
  get contactPhase(){return [this.frontContact,this.rearContact]}
  reset(){
    super.reset();
    this.phaseChoice=0;
    this.phaseWindow=this.phaseChanged=false;
    this.phaseEntry=null;
    this.frontContact=this.rearContact=this.previewRisk=0;
  }
  step(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    // Filter wheel loads but drop the corresponding gate on loss of contact.
    this.phaseWindow=this.phaseChanged=false;
    const loaded=i=>clip((Math.min(force[i],force[i+1])-8)/52);
    const lf=loaded(0),lr=loaded(2);
    const cf=this.frontContact=Math.min(lf,.40*this.frontContact+.60*lf);
    const cr=this.rearContact=Math.min(lr,.40*this.rearContact+.60*lr);
    if(!this.braking||obs.body[0]<=0)return a;
    let f=0,r=0;
    for(const p of surface.faces){
      if(p.n<2)continue;
      const h=clip((p.h-.072)/.006)*this.braking,x=p.x-surface.x;
      f=Math.max(f,h*(1-Math.abs(x-.318)/.17));
      r=Math.max(r,h*(1-Math.abs(x+.018)/.16));
    }
    const g=Math.max(f,r);
    if(!g)return a;
    this.phaseWindow=true;
    // Project body pitch forward 105 ms. Predictive control uses IMU and
    // contact feedback only, not the eventual success or ground friction.
    const pitch=obs.body[3]*.1,omega=obs.body[4]/.3;
    const preview=pitch+.105*omega;
    const err=Math.tanh((obs.body[0]-obs.speed)*4);
    const projected=this.phaseAblate==='preview'?pitch:preview;
    const risk=this.previewRisk=Math.max(.76*this.previewRisk,
      clip((Math.abs(projected)-.255)/.22),clip((Math.abs(err)-.55)*1.8)*(1-Math.min(cf,cr)));
    if(!this.phaseEntry){
      const x=this.phaseEntry=[err,this.deficit,obs.speed,pitch,omega,preview,cf,cr,
        this.share,this.frontShare,this.risk,this.braking,a[2],a[5],f,r,this.handoff];
      let t=this.phaseTree;
      while(t&&t.mode==null)t=x[t.feature]<=t.cut?t.left:t.right;
      this.phaseChoice=t?.mode??1;
    }
    if(!this.phaseChoice)return a;
    const w=this.phaseChoice===2?this.phaseAlt:this.phasePolicy;
    // Posture branch: only unload the swinging axle with opposite support.
    // Propulsion branch: leave the wheel request unchanged while airborne.
    const lean=Math.tanh(-3.6*(projected+.18)),e=.60*err+.40*this.deficit;
    // Test-only interventions leave the first-event selector unchanged.
    const gated=this.phaseAblate!=='contact',front=gated?cf:1,rear=gated?cr:1;
    const swingF=gated?f*cr*(1-.5*cf):f,swingR=gated?r*cf*(1-.5*cr):r;
    const z=g*(1-.65*risk);
    const v=[swingF*(w[0]+w[4]*lean),swingF*(w[1]+w[5]*lean),
      front*z*(w[8]*e+w[10]*(err-this.deficit))+front*r*w[12]+front*g*risk*w[14]*lean,
      swingR*(w[2]+w[6]*lean),swingR*(w[3]+w[7]*lean),
      rear*z*(w[9]*e+w[11]*(err-this.deficit))+rear*f*w[13]+rear*g*risk*w[15]*lean];
    const cap=[.25,.4,5,.25,.4,5];
    this.queue=a.map((x,i)=>Math.min(cap[i],Math.max(-cap[i],x+v[i])));
    this.phaseChanged=this.queue.some((x,i)=>Math.abs(x-a[i])>1e-10);
    this.wheel=Math.max(this.wheel,Math.abs(a[2]-this.queue[2]),Math.abs(a[5]-this.queue[5]));
    return this.queue;
  }
}

// Reconsider recovery while braking, including the interval between two lifts.
// The pressure estimate uses contacts, wheel slip and available command space.
export class Settle extends Phase {
  constructor(params){
    super(params);
    this.settleTree=params.settleTree;
    this.settlePolicies=this.settleTree?[params.settle,params.settleAlt,params.settleOther]:[params.settle];
    for(const w of this.settlePolicies)if(w?.length!==18||!w.every(Number.isFinite)||w[0]<=w[1]||w[1]<0||w[5]<=0||w[5]>1||w[6]<0||w[6]>=1)
      throw Error('Invalid recovery duration policy');
  }
  reset(){
    super.reset();
    this.settleEntry=null;
    this.settleChoice=0;
    this.settleEntries=this.settleExits=this.settleReentries=this.settleForced=0;
    this.settleCapacity=this.settleReady=this.settleScore=this.afterRelease=0;
    this.settleActive=this.settleWindow=this.settleChanged=this.released=false;
  }
  step(obs,surface,d,axle,force){
    const a=super.step(obs,surface,d,axle,force);
    let front=0,rear=0,g=0;
    this.settleChanged=false;
    if(obs.body[0]>0&&this.braking>.01)for(const e of surface.faces){
      if(e.n<2)continue;
      const h=clip((e.h-.072)/.006),x=e.x-surface.x;
      g=Math.max(g,h*clip(Math.min((.68-x)/.14,(x+.43)/.12)));
      front=Math.max(front,h*(1-Math.abs(x-.31)/.17));
      rear=Math.max(rear,h*(1-Math.abs(x+.024)/.17));
    }
    this.settleWindow=g>0;
    if(!g){
      if(this.settleActive)this.settleForced++;
      this.settleActive=this.released=false;
      this.settleCapacity=this.settleReady=this.settleScore=this.afterRelease=0;
      return a;
    }
    const cf=this.frontContact,cr=this.rearContact;
    const err=Math.tanh((obs.body[0]-obs.speed)*4);
    const tilt=.1*obs.body[3]+.35*obs.body[4];
    const lean=Math.tanh(-3.8*(tilt+.18));
    const f=cf*clip(1-a[2]/5)/(1+Math.abs(axle[0]-obs.speed));
    const r=cr*clip(1-a[5]/5)/(1+Math.abs(axle[1]-obs.speed));
    const cap=this.settleCapacity=.5*(f+r);
    // Select a gain set once. All sets retain the same 50 Hz decision loop.
    if(!this.settleEntry){
      const x=this.settleEntry=[obs.body[0],err,this.deficit,tilt,lean,cf,cr,cap,this.share,
        this.frontShare,this.handoff,this.risk,this.braking,a[2],a[5],this.phaseRisk];
      let t=this.settleTree;
      while(t&&t.mode==null)t=x[t.feature]<=t.cut?t.left:t.right;
      this.settleChoice=t?.mode??0;
    }
    const w=this.settlePolicies[this.settleChoice];
    const trust=Math.min(cf,cr)*clip(1-2*Math.abs(this.share-this.frontShare));
    this.settleReady+=w[5]*(trust-this.settleReady);
    const demand=Math.max(this.phaseRisk,clip((Math.abs(tilt)-.24)*5))+
      w[2]*Math.abs(err)+w[3]*Math.max(0,this.deficit)*(1-cap)+w[4]*(1-this.settleReady);
    const score=this.settleScore=this.reassess?this.reassess(demand,obs,tilt,cf,cr):demand;
    if(this.settleActive){
      if(score<w[1]&&this.settleAblate!=='hold'){
        this.settleActive=false;
        this.settleExits++;
        this.afterRelease=1;
        this.released=true;
      }
    }else if(score>w[0]+(this.settleAblate==='rebound'?0:this.afterRelease*w[7])){
      this.settleEntries++;
      if(this.released)this.settleReentries++;
      this.settleActive=true;
      this.afterRelease=0;
    }
    // A separate, fading load-transfer correction is allowed after exit.
    const tail=this.settleAblate==='tail'?0:this.afterRelease;
    this.afterRelease*=w[6];
    if(!this.settleActive&&tail<.01)return a;
    const z=this.settleActive?1:0,bias=2*(this.frontShare-this.share);
    const drive=(w[8]*err+w[9]*this.deficit)*z+w[10]*tail*err;
    const shift=(w[11]*lean*z+w[12]*tail*bias)*Math.min(f,r);
    const load=tail*w[13]*bias;
    const v=[z*front*cr*w[14],z*front*cr*w[15]*lean+cf*load,drive*f+shift,
             z*rear*cf*w[16],z*rear*cf*w[17]*lean-cr*load,drive*r-shift];
    if(this.revise)this.revise(v,{z,front,rear,cf,cr,f,r,err,bias,lean});
    const limit=[.25,.4,5,.25,.4,5];
    this.queue=a.map((x,i)=>Math.min(limit[i],Math.max(-limit[i],x+g*this.braking*v[i])));
    this.settleChanged=this.queue.some((x,i)=>Math.abs(x-a[i])>1e-10);
    this.wheel=Math.max(this.wheel,Math.abs(a[2]-this.queue[2]),Math.abs(a[5]-this.queue[5]));
    return this.queue;
  }
}

// Judge the recent outcome of a correction instead of using elapsed time
// as a proxy. The deployed actor only uses present and past observations.
export class Effect extends Settle {
  constructor(params){
    super(params);
    this.effectPolicy=params.effect;
    if(this.effectPolicy?.length!==18||!this.effectPolicy.every(Number.isFinite))
      throw Error('Invalid recovery effectiveness policy');
  }
  reset(){
    super.reset();
    this.clearEffect();
  }
  clearEffect(){
    this.effectHistory=[];
    this.effectLag=this.effectValue=this.effectGain=this.effectDrive=0;
  }
  step(...args){
    const a=super.step(...args);
    if(!this.settleWindow&&this.effectHistory.length)this.clearEffect();
    return a;
  }
  reassess(score,obs,tilt,cf,cr){
    const w=this.effectPolicy,h=this.effectHistory;
    const angle=Math.abs(.1*obs.body[3]),error=obs.body[0]-obs.speed;
    const change=h.length?Math.abs(this.share-h.at(-1).share):0;
    h.push({angle,error,share:this.share,change,contact:Math.max(cf,cr)});
    if(h.length>8)h.shift();
    const mean=k=>h.reduce((s,c)=>s+c[k],0)/h.length;
    const lag=this.effectLag=mean('error')*.02*h.length;
    const trend=Math.tanh((h[0].angle-angle)*7);
    const progress=this.effectDrive=Math.tanh(lag*42);
    const transfer=mean('contact')-Math.tanh(3*mean('change'));
    const value=this.effectValue=this.effectAblate==='history'?0:
      Math.tanh(w[0]*trend-w[1]*Math.abs(progress)+w[2]*transfer+w[3]*Math.tanh(5*(Math.abs(h[0].error)-Math.abs(error))));
    if(this.effectAblate==='history')this.effectDrive=0;
    this.effectGain=0;
    return score+(this.effectAblate==='timing'?0:
      this.settleActive?w[4]+w[5]*value+w[6]*Math.abs(this.effectDrive):w[7]*value);
  }
  revise(v,{z,front,rear,cf,cr,f,r,err,bias,lean}){
    const w=this.effectPolicy,value=this.effectValue,lag=this.effectDrive;
    const gain=this.effectGain=this.effectAblate==='actions'?1:1.5*clip((w[8]+w[9]*value+w[10]*Math.abs(lag))/1.5);
    if(this.effectAblate==='actions')return;
    for(let j=0;j<6;j++)v[j]*=gain;
    const request=z*(w[11]*err+w[12]*lag),shift=z*w[13]*bias*Math.min(f,r);
    v[2]+=request*f+shift;
    v[5]+=request*r-shift;
    v[1]+=z*front*cr*(w[14]+w[15]*lean);
    v[4]+=z*rear*cf*(w[16]+w[17]*lean);
  }
}

// Evaluate axle allocation *after* choosing the hip/knee response. Each row
// of axle values compares a front/rear bias to Effect at the SAME posture.
export class Conditional extends Effect {
  constructor(params){
    super(params);
    const model=params.conditional;
    const valid=(node,d=0)=>Array.isArray(node)?d<8&&node.length===4&&
      Number.isInteger(node[0])&&node[0]>=0&&node[0]<22&&Number.isFinite(node[1])&&
      valid(node[2],d+1)&&valid(node[3],d+1):Number.isFinite(node)&&Math.abs(node)<=1;
    if(model?.version!==1||model.heads?.length!==5||
       !model.heads.every(t=>Array.isArray(t)&&t.length>0&&t.every(n=>valid(n)))||
       ![model.pose,model.drive].every(v=>v>=0&&v<=1))
      throw Error('Invalid conditional recovery policy');
    this.conditionalPolicy=model;
  }
  reset(){
    super.reset();
    this.clearAllocation();
  }
  clearAllocation(){
    this.conditionalAge=0;
    this.conditionalX=null;
    this.allocation=0;
    this.values=null;
  }
  step(...args){
    const a=super.step(...args);
    if(!this.settleActive)this.clearAllocation();
    return a;
  }
  select(x){
    const m=this.conditionalPolicy;
    const predict=j=>{
      let y=0;
      for(let n of m.heads[j]){
        while(Array.isArray(n))n=x[n[0]]<=n[1]?n[2]:n[3];
        y+=n;
      }
      return y/m.heads[j].length;
    };
    const score=predict(0),pose=Number(score>m.pose);
    const front=predict(1+2*pose),rear=predict(2+2*pose);
    this.values=[score,front,rear];
    return 3*pose+(Math.max(front,rear)>m.drive?(front>rear?1:2):0);
  }
  revise(v,c){
    const ref=v.slice();
    super.revise(v,c);
    if(!c.z)return;
    const {front,rear,cf,cr,f,r,err,bias,lean}=c;
    this.conditionalX=null;
    // The first tick and all exit tails remain unmodified.
    if(++this.conditionalAge<2)return;
    if((this.conditionalAge-2)%10===0){
      const x=this.conditionalX=[front,rear,cf,cr,f,r,err,bias,lean,this.share,this.deficit,
        this.phaseRisk,this.settleReady,this.braking,this.effectValue,this.effectDrive,
        ref[1]-v[1],ref[4]-v[4],v[2],v[5],this.conditionalAge/100,this.risk];
      this.allocation=this.select(x);
    }
    if(this.allocation>=3)for(const i of [0,1,3,4])v[i]=ref[i];
    // Loaded axle request, in wheel speed residual units. Contact and slip
    // scale the available authority. Settle applies common final saturation.
    const drive=this.allocation%3;
    if(!drive)return;
    const demand=1.5*err+.80*this.effectDrive;
    const shift=(drive===1?1:-1)*Math.min(f,r)*.55;
    v[2]+=demand*f*(drive===1?1:.2)+shift;
    v[5]+=demand*r*(drive===2?1:.2)-shift;
  }
}

// One fixed leg decision and three time scales for the three axle choices.
// Each pair of regression heads is relative to the unmodified drive request.
export class Horizon extends Conditional {
  constructor(params){
    super(params);
    const model=params.horizon;
    const valid=(n,level=0)=>Array.isArray(n)?level<8&&n.length===4&&Number.isInteger(n[0])&&
      n[0]>=0&&n[0]<26&&Number.isFinite(n[1])&&valid(n[2],level+1)&&valid(n[3],level+1):
      Number.isFinite(n)&&Math.abs(n)<=1;
    if(model?.version!==1||model.heads?.length!==6||
       !model.heads.every(h=>Array.isArray(h)&&h.length>0&&h.every(t=>valid(t)))||
       model.weights?.length!==3||!model.weights.every(x=>Number.isFinite(x)&&x>=0)||
       Math.abs(model.weights.reduce((s,v)=>s+v)-1)>1e-8||
       !Number.isFinite(model.margin)||model.margin<0||model.margin>1)
      throw Error('Invalid multi-horizon recovery policy');
    this.horizonPolicy=model;
  }
  clearAllocation(){
    super.clearAllocation();
    this.horizons=null;
  }
  select(state){
    const previous=super.select(state);
    const pose=Number(previous>=3);
    const x=[...state,pose,...this.values],m=this.horizonPolicy;
    const q=m.heads.map(trees=>{
      let s=0;
      for(let n of trees){
        while(Array.isArray(n))n=x[n[0]]<=n[1]?n[2]:n[3];
        s+=n;
      }
      return s/trees.length;
    });
    const byTime=m.weights.map((_,i)=>[0,q[2*i],q[2*i+1]]);
    const estimate=[0,1,2].map(a=>m.weights.reduce((s,w,i)=>s+w*byTime[i][a],0));
    const rank=estimate.slice();
    rank[0]=m.margin;
    const [chosen,other]=[0,1,2].sort((a,b)=>rank[b]-rank[a]);
    this.values=[this.values[0],estimate[1],estimate[2]];
    // Signed preference for the selected action over the runner-up.
    // A negative number indicates disagreement with the aggregate ranking.
    this.horizons=byTime.map(row=>row[chosen]-row[other]);
    return 3*pose+chosen;
  }
}

// A learned gate over 400 ms, 1.2 s and the physical episode end.
// The traction heads predict returns from contact impulses. Only causal
// observations reach the actor; contact-force measurements stay in the audit.
export class Blend extends Horizon {
  constructor(params){
    super(params);
    const m=params.blend,g=m?.gate;
    const valid=(n,level=0)=>Array.isArray(n)?level<8&&n.length===4&&Number.isInteger(n[0])&&
      n[0]>=0&&n[0]<26&&Number.isFinite(n[1])&&valid(n[2],level+1)&&valid(n[3],level+1):
      Number.isFinite(n)&&Math.abs(n)<=1;
    const vector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
    if(m?.version!==1||m.heads?.length!==12||
       !m.heads.every(h=>Array.isArray(h)&&h.length>0&&h.every(t=>valid(t)))||
       !vector(g?.columns,14)||!g.columns.every(i=>Number.isInteger(i)&&i>=0&&i<26)||
       !vector(g.prior,3)||!g.prior.every(v=>v>0)||!vector(g.center,14)||
       !vector(g.scale,14)||!g.scale.every(v=>v>0)||g.matrix?.length!==14||
       !g.matrix.every(row=>vector(row,3))||
       ![m.force,m.margin,m.strength].every(v=>Number.isFinite(v)&&v>=0)||
       m.force>1||m.margin>1||m.strength>5)throw Error('Invalid adaptive traction policy');
    this.blendPolicy=m;
  }
  clearAllocation(){
    super.clearAllocation();
    this.blendWeights=this.tractionValues=null;
  }
  select(state){
    const pose=Number(super.select(state)>=3),x=[...state,pose,...this.values];
    const m=this.blendPolicy,g=m.gate;
    const scores=g.prior.map(p=>Math.log(p));
    for(let j=0;j<g.columns.length;j++){
      const z=Math.max(-3,Math.min(3,(x[g.columns[j]]-g.center[j])/g.scale[j]));
      for(let i=0;i<3;i++)scores[i]+=m.strength*z*g.matrix[j][i];
    }
    const max=Math.max(...scores),p=scores.map(v=>Math.exp(v-max));
    const weights=this.blendWeights=p.map(v=>v/(p[0]+p[1]+p[2]));
    const q=m.heads.map(trees=>{
      let s=0;
      for(let n of trees){
        while(Array.isArray(n))n=x[n[0]]<=n[1]?n[2]:n[3];
        s+=n;
      }
      return s/trees.length;
    });
    this.tractionValues=[0,1].map(k=>weights.reduce((s,w,i)=>s+w*q[6+2*i+k],0));
    const byTime=weights.map((_,t)=>[0,...[0,1].map(k=>{
      const j=2*t+k;
      return (1-m.force)*q[j]+m.force*q[j+6];
    })]);
    const estimate=[0,1,2].map(a=>weights.reduce((s,w,i)=>s+w*byTime[i][a],0));
    this.values=[this.values[0],estimate[1],estimate[2]];
    estimate[0]=m.margin;
    const [chosen,other]=[0,1,2].sort((a,b)=>estimate[b]-estimate[a]);
    this.horizons=byTime.map(row=>row[chosen]-row[other]);
    return 3*pose+chosen;
  }
}

// A finite action library, three consecutive 200 ms axle commands per action.
// The Blend posture and nominal traction loops keep reacting every 20 ms.
// Motor offsets are applied only while the same recovery is active.
export class Chain extends Blend {
  constructor(params){
    super(params);
    const m=params.chain;
    const valid=(n,depth=0)=>Array.isArray(n)?depth<8&&n.length===4&&
      Number.isInteger(n[0])&&n[0]>=0&&n[0]<31&&Number.isFinite(n[1])&&
      valid(n[2],depth+1)&&valid(n[3],depth+1):Number.isFinite(n)&&Math.abs(n)<=1;
    const heads=(name,count)=>m[name]?.length===count&&m[name].every(
      trees=>Array.isArray(trees)&&trees.length>0&&trees.every(t=>valid(t)));
    if(m?.version!==1||!heads('sequence',4)||!heads('instant',3)||!heads('front',4)||!heads('usable',5)||
      ![m.frontScale,m.usableScale].every(v=>Number.isFinite(v)&&v>0)||
      ![m.margin,m.gain].every(v=>Number.isFinite(v)&&v>=0&&v<=2)||
      m.plans?.length!==5||!m.plans.every(p=>p.length===3&&p.every(slot=>slot.length===4&&
        slot.every((v,i)=>Number.isFinite(v)&&Math.abs(v)<=(i<2?1:.35))))||
      !m.plans[0].flat().every(v=>v===0))throw Error('Invalid multi-step drive model');
    this.chainPolicy=m;
  }
  clearAllocation(){
    super.clearAllocation();
    this.direct=this.chainAction=this.chainValue=this.frontPrediction=this.forecast=null;
    this.chainStarted=false;
    this.slot=0;
  }
  score(x){
    const m=this.chainPolicy;
    const predict=group=>group.map(trees=>{
      let s=0;
      for(let n of trees){
        while(Array.isArray(n))n=x[n[0]]<=n[1]?n[2]:n[3];
        s+=n;
      }
      return s/trees.length;
    });
    const values=[0,...predict(m.single?m.instant:m.sequence)];
    const immediate=predict(m.front).map(v=>v*m.frontScale);
    immediate.splice(2,0,immediate[1]);
    if(m.single)values.splice(2,0,values[1]);
    const usable=predict(m.usable).map(v=>v*m.usableScale);
    const target=m.single?immediate:usable;
    const q=values.map((v,i)=>v+m.gain*Math.tanh((target[i]-target[0])/(m.single?.45:1.2)));
    let best=0;
    for(let i=1;i<q.length;i++)if(q[i]>(best?q[best]:m.margin))best=i;
    this.chainAction=best;
    this.chainValue=q[best];
    this.frontPrediction=immediate[best];
    this.forecast=usable[best];
  }
  step(...args){
    const action=super.step(...args);
    this.chainStarted=false;
    if(!this.settleActive||this.conditionalAge<2)return action;
    const m=this.chainPolicy;
    const tick=(this.conditionalAge-2)%(m.single?10:30);
    if(tick===0&&this.conditionalX){
      this.score([...this.conditionalX,Number(this.allocation>=3),...this.values,
                  ...this.blendWeights,...this.tractionValues]);
      this.chainStarted=true;
    }
    this.slot=Math.floor(tick/10);
    this.direct=this.chainAction?m.plans[this.chainAction][this.slot].slice():null;
    if(m.noTorque&&this.direct)this.direct[2]=this.direct[3]=0;
    return action;
  }
}


// Smooth, action-conditional advantage over the base Chain pulse. Every
// 200 ms we solve a bounded 4-D quadratic in wheel rates and motor torques.
const driveLimits=[1,1,.35,.35];
const bound=(x,s=1)=>Math.max(-s,Math.min(s,x));
const meanOf=v=>v.reduce((a,b)=>a+b,0)/v.length;
function ensemble(model,x){
  const scaled=x.map((v,i)=>bound((v-model.center[i])/model.scale[i],4));
  return model.nets.map(net=>{
    let v=scaled;
    for(const [j,[w,b]] of net.entries())v=w.map((r,k)=>{
      let t=b[k];
      for(let i=0;i<r.length;i++)t+=r[i]*v[i];
      return j===2?t:Math.tanh(t);
    });
    return {s:v.slice(0,4),c:v.slice(4,8).map(z=>.4/(1+Math.exp(-z))),
      mu:v[8]*4,h:v.slice(9,13),var:.15+Math.exp(Math.max(-4,Math.min(5,v[13]+1)))};
  });
}
export class Delta extends Chain {
  constructor(params){
    super(params);
    const m=params.delta;
    const ok=(a,n)=>a?.length===n&&a.every(Number.isFinite);
    const shape=[38,40,24,14];
    if(m?.version!==1||!ok(m.center,38)||!ok(m.scale,38)||m.scale.some(v=>v<=0)||
       ![m.sigma,m.ridge,m.trust,m.risk,m.gain].every(v=>Number.isFinite(v)&&v>=0&&v<=20)||
       !m.sigma||m.nets?.length!==5||!m.nets.every(net=>net.length===3&&net.every(([w,b],j)=>
        ok(b,shape[j+1])&&w.length===shape[j+1]&&w.every(a=>ok(a,shape[j])))))
      throw Error('Invalid continuous motor policy');
    this.deltaPolicy=m;
  }
  clearAllocation(){
    super.clearAllocation();
    this.deltaStarted=false;
    this.deltaAction=this.deltaValue=this.deltaFront=this.tractionStd=null;
  }
  optimize(){
    const m=this.deltaPolicy,origin=this.direct??[0,0,0,0];
    const x=[...this.conditionalX,Number(this.allocation>=3),...this.values,...this.blendWeights,
             ...this.tractionValues,...origin,this.slot,this.chainValue,this.frontPrediction];
    const outputs=ensemble(m,x);
    const a=origin.map((v,j)=>v/driveLimits[j]);
    const forecast=z=>{
      const estimates=outputs.map(o=>o.h.reduce((mu,h,i)=>mu+h*z[i],o.mu));
      const avg=meanOf(estimates);
      return [Math.max(0,avg),m.sigma*Math.sqrt(meanOf(outputs.map((o,i)=>o.var+(estimates[i]-avg)**2)))];
    };
    const relative=z=>meanOf(outputs.map(o=>o.s.reduce((v,b,i)=>
      v+b*(z[i]-a[i])-.5*o.c[i]*(z[i]**2-a[i]**2),0)));
    // The prior uncertainty scales both the traction bonus and a stay-close cost.
    const uncertainty=forecast(a)[1];
    const confidence=1/(1+m.risk*uncertainty);
    const stay=m.trust/confidence;
    const z=a.map((v,j)=>{
      const b=meanOf(outputs.map(o=>o.s[j]+confidence*m.gain*o.h[j]));
      const c=meanOf(outputs.map(o=>o.c[j]));
      const optimum=bound((b+stay*v)/(c+m.ridge+stay));
      return m.coarse?Math.round(optimum*2)/2:optimum;
    });
    this.deltaValue=relative(z);
    [this.deltaFront,this.tractionStd]=forecast(z);
    if(![...z,this.deltaValue,this.deltaFront,this.tractionStd].every(Number.isFinite))
      throw Error('Non-finite continuous action');
    this.deltaAction=z.map((v,j)=>v*driveLimits[j]);
  }
  step(...args){
    const action=super.step(...args);
    this.deltaStarted=false;
    if(!this.settleActive||this.conditionalAge<2)return action;
    if(this.conditionalX){
      this.optimize();
      this.deltaStarted=true;
    }
    this.direct=this.deltaAction;
    return action;
  }
}
