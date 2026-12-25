// Anticipate loss of diagonal support as body pitch and yaw increase together.
import {clip} from './quad_policy.js?v=a5c001676eaa';
const unit=x=>Math.min(1,Math.max(0,x));

export function initApproach(actor){
  actor.catch=0;
  actor.swing=[0,0];
  actor.correctionKnee=[0,0,0,0];
}

export function approach(actor,out,rot,gyro,speed,cmd,g){
  const w=g.weights;
  const pitch=Math.atan2(-rot[6],Math.hypot(rot[0],rot[3]))+.085*gyro[1];
  const f=actor.flex;
  const diagonal=Math.max(Math.min(f[0],f[3]),Math.min(f[1],f[2]));
  const cue=Math.min((pitch-.115)/.012,(Math.abs(gyro[2])-.63)/.10,
                     (diagonal-.18)/.04,(speed-cmd-.15)/.06,(actor.balance+.24)/.14);
  // A command transition lets the braking controller take over smoothly.
  actor.catch=Math.max(unit(cue)*(1-actor.handover),.91*actor.catch);
  if(actor.catch<1e-4){
    if(actor.catch||actor.swing[0]||actor.swing[1])initApproach(actor);
    return;
  }
  const a=actor.catch;
  for(let j=0;j<2;j++)actor.swing[j]=Math.max(unit((f[j]-.05)*4),.91*actor.swing[j]);
  for(let j=0;j<4;j++){
    const b=j>>1,side=j%2;
    const u=actor.swing[side];
    const fold=b?w[4]+w[5]*(actor.swing[1-side]-u):u*w[0]+(1-u)*w[1];
    const hip=b?w[6]:u*w[2]+(1-u)*w[3];
    const k=3*j+2;
    const trim=actor.correctionKnee[j]+=clip(a*fold-actor.correctionKnee[j],.065);
    out.legs[k]=clip(out.legs[k]-trim,.4);
    out.legs[k-1]=clip(out.legs[k-1]+.52*trim+a*hip,.25);
  }
  for(const [b,k] of [2,5].entries()){
    const push=w[7]*clip(cmd-speed,.5)+w[8]*(1-2*b)*actor.balance;
    const value=clip(out.delta[k]+a*push,5);
    actor.assist[b]+=value-out.delta[k];
    out.delta[k]=value;
  }
  out.steer=clip(out.steer-a*w[9]*clip(gyro[2],1),5);
}
