// Same feedback and policy weights as traction_policy.py. No course geometry,
// absolute position or surface labels are passed to the controller.
import {Quad,clip,median,DX,axle} from './quad_policy.js?v=2587ffc6b0dd';

export class Traction extends Quad {
  constructor(base,policy,feedback=true){
    super(base);
    if(policy?.version!=='D1-traction-v1')throw Error('Missing D1 contact feedback policy');
    this.a=policy.parameters;
    this.feedback=feedback;
    // Delta parameters must never mutate the archived Quad policy.
    this.w={...this.w};
    const updates={front_lead:'lead_front',rear_lead:'lead_rear',front_peak:'lift_front',
                   rear_peak:'lift_rear',slew:'slew',steer:'heading',damping:'yaw_rate',
                   track:'track',lateral:'lateral'};
    for(const [key,param] of Object.entries(updates))this.w[key]+=this.a[param];
  }
  reset(){
    super.reset();
    this.memory=[new Map(),new Map()];
    this.slip=this.skew=0;
  }
  sense(){
    const {map:m,a,force}=this;
    const residual=axle.map((x,i)=>this.hubs[i]-m.sample(i%2,x));
    for(const [side,row] of this.memory.entries()){
      for(const key of row.keys()){
        if(key*DX>=m.travel-.5)break;
        row.delete(key);
      }
      if(m.age>16)row.clear();
      if(!this.feedback||force[side]<=20)continue;
      const others=residual.filter((_,i)=>i!==side&&force[i]>20);
      if(!others.length)continue;
      const x=axle[side],key=Math.floor((m.travel+x)/DX+.5);
      if(!m.z[side].has(key))continue;
      // Remove common chassis heave before storing the front contact residual.
      const diff=clip(residual[side]-median(others),.030);
      const z=[-.08,0,.08].map(dx=>m.sample(side,x+dx));
      let gain=a.contact_gain*Math.min(1,(force[side]-20)/90);
      if(Math.max(...z)-Math.min(...z)>.018)gain*=a.edge_gain;
      const value=clip(diff*gain,.016);
      row.set(key,row.has(key) ? .45*row.get(key)+.55*value : value);
    }
    this.skew=this.feedback?clip((force[0]-force[1])/250,1):0;
  }
  surface(rear,side,x,lead){
    if(!rear)return super.surface(rear,side,x,lead);
    const xs=[x,x+lead*.5,x+lead,x-.045,x-.09];
    const raw=xs.map(px=>this.map.sample(side,px)),row=this.memory[side];
    const corrected=xs.map((px,i)=>{
      const key=Math.floor((this.map.travel+px)/DX+.5);
      const corr=.6*(row.get(key)??0)+.2*((row.get(key-1)??0)+(row.get(key+1)??0));
      return raw[i]+corr;
    });
    const top=Math.max(...corrected.slice(0,4));
    this.correction[side]=top-Math.max(...raw.slice(0,4));
    return [top,corrected[4]];
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    const out=super.step(depth,rot,gyro,speed,cmd,{...action,steer:0},velocity);
    const lateral=(-rot[3]*velocity[0]+rot[0]*velocity[1])/Math.max(.25,Math.hypot(rot[3],rot[0]));
    this.slip+=.28*(lateral-this.slip);
    const a=this.a,assist=Math.min(1,Math.max(...this.flex.map(Math.abs))*4);
    for(const j of [2,5])out.delta[j]=clip(out.delta[j]+a.push*assist,5);
    for(const j of [0,1]){
      const load=a.support*this.skew*(1-2*j)*assist;
      const k=3*(2+j);
      out.legs[k+2]=clip(out.legs[k+2]-load,.4);
      out.legs[k+1]=clip(out.legs[k+1]+.5*load,.25);
    }
    out.steer=action.steer+clip(out.steer-a.slip*this.slip+a.shift*250*this.skew*assist,5);
    return out;
  }
}
