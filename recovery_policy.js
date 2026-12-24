// Compact mixed-terrain residual. Only the optical edge tracks in the
// navigator's local frame, the IMU and wheel feedback enter this controller.
const clip=(x,l=-1,h=1)=>Math.max(l,Math.min(h,x));
const gate=x=>clip(x,0,1);
const level=e=>gate((e.h-.063)/.006);

export class Recovery {
  constructor(policy){
    if(policy?.version!=='D1-recovery-web-v1')throw Error('High-step controller unavailable');
    this.w=policy;
  }
  trim(original,yaw,rate,surface){
    const {heading,damping,steer_limit,deadband}=this.w.alignment;
    let approach=0;
    for(const e of surface.faces)if(e.n>=2){
      const d=e.x-surface.x;
      if(d>-.35&&d<=.55)return original;
      approach=Math.max(approach,level(e)*gate((1.28-d)/.25)*gate((d-.55)/.22));
    }
    const m=approach*gate((Math.abs(yaw)-deadband)/.012);
    if(!m)return original;
    return original+m*(clip(-heading*yaw-damping*rate,-steer_limit,steer_limit)-original);
  }
  plan(e,previous){
    const u=level(e);
    if(!u)return;
    const blend=gate((e.h-.071)/.008);
    const [a,b]=this.w.transfer;
    const weight=k=>u*(a[k]+(b[k]-a[k])*blend);
    const prior=previous&&level(previous)>.5&&e.x-previous.x<.5;
    const gap=prior?clip((e.x-previous.x-.30)/.018):0;
    e.trigger[0]=clip(e.trigger[0]+weight(prior?'front_follow':'front_entry'),.07,.30);
    e.trigger[1]=clip(e.trigger[1]+weight(prior?'rear_follow':'rear_entry')+gap*weight('gap'),.07,.30);
    e.gain[0]*=1+weight('front_gain');
    e.gain[1]*=1+weight('rear_gain');
    e.transfer=['wheel_bias','speed_feedback','load_transfer','pitch_hip','pitch_knee'].map(weight);
  }
  drive(edges,x,body,speed,out){
    let load=0,action;
    for(const e of edges)if(e.transfer){
      const d=e.x-x;
      const w=gate(Math.min((.54-d)/.15,(d+.36)/.15));
      if(w>load){load=w;action=e.transfer}
    }
    if(!action)return;
    const [bias,gain,transfer,hip,knee]=action;
    const tilt=load*clip(body[3]*.55+body[4]*.6);
    const lag=clip((body[0]-speed)*4);
    const shift=load*transfer*clip((out[1]-out[4])*3);
    const push=load*(bias+gain*lag);
    out[2]=clip(out[2]+push+shift,-5,5);
    out[5]=clip(out[5]+push-shift,-5,5);
    out[3]=clip(out[3]+tilt*hip,-.25,.25);
    out[4]=clip(out[4]+tilt*knee,-.4,.4);
  }
}
