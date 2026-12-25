// Estimated longitudinal slip from loaded wheel odometry and inertial velocity.
// No simulator state, course parameters or friction data enter the controller.
import {Grip} from './grip_policy.js?v=a962b712b521';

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
