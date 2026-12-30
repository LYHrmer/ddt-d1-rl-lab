// Display-only meter. It uses the same encoders as Axis, including the one
// command delay and all five 250 Hz pulses. Neither branch runs a second
// plant. A torque difference is relative to the reference on this packet.
import {KeelSession} from './keel_driver.js?v=6c6263857a98';
import {VistaController} from './vista_io.js?v=6c6263857a98';
import {servo} from './axis_io.js?v=6c6263857a98';

class MeteredController extends VistaController {
  constructor(weights){
    super(weights);
    this.feedback=[];
  }

  sample(packet){
    super.sample(packet);
    const effect=this.policy.effects.at(-2);
    if(!effect||this.est.count%2===0)return;
    const pulse=(this.est.count-1)%10;
    const current=servo(packet,effect.issued),baseline=servo(packet,effect.base);
    const delta=current.map((v,i)=>Math.abs(v-baseline[i]));
    if(!pulse)this.feedback.push({tick:effect.tick,first:delta,peak:delta.slice()});
    else{
      const {peak}=this.feedback.at(-1);
      delta.forEach((v,j)=>peak[j]=Math.max(v,peak[j]));
    }
  }
}

// Only copy newly completed samples. An old frame cannot alter the policy,
// a later frame, or a trace that the user is currently inspecting.
function append(previous=[],rows){
  if(previous.length===rows.length)return Object.freeze(previous);
  const added=structuredClone(rows.slice(previous.length));
  for(const row of added){
    for(const field of Object.values(row))if(Array.isArray(field))Object.freeze(field);
    Object.freeze(row);
  }
  return Object.freeze(previous.concat(added));
}

export class VistaSession extends KeelSession {
  constructor(M,robot,terrain,weights,now){
    super(M,robot,terrain,weights,now,MeteredController);
    this.poses=[];
  }

  advance(){
    // Geometry is for the renderer only. The pose at t = (tick - 1)*20 ms
    // precedes the command, not its release from the FIFO one tick later.
    const {bodies,x,y,z,roll,pitch,yaw,geoms}=this.state,deg=180/Math.PI;
    this.poses.push({bodies,x,y,z,roll:roll*deg,pitch:pitch*deg,yaw:yaw*deg,
      railX:this.ids.map(i=>geoms[i].pos[0]),t:this.poses.length*.02});
    super.advance();
  }

  drive(...args){
    const frame=super.drive(...args);
    const {effects,stopTrace}=this.controller.policy;
    const old=this.snapshot;
    if(!old||old.effects.length!==effects.length){
      this.snapshot=Object.freeze({
        effects:append(old?.effects,effects),
        stopTrace:append(old?.stopTrace,stopTrace),
        feedback:append(old?.feedback,this.controller.feedback)
      });
    }
    frame.cedar=this.snapshot;
    if(this.terminal)frame.cedarPoses=this.poses;
    return frame;
  }
}
