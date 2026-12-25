// Slip-gated stair residual. Observations mirror grip_policy.Grip, with no
// access to a course ID, ground-truth friction, contact solver or world pose.
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
export class Grip {
  constructor(params){
    this.w=params.webControl??params.control;
    if(this.w.length!==10||!this.w.every(Number.isFinite))throw Error('Invalid stair residual');
    this.ticks=this.slip=this.peak=this.active=0;
  }
  step({body,speed},surface,d){
    if(body[0]<=0){
      this.ticks=this.slip=this.peak=0;
      return d;
    }
    if(this.ticks<16){
      this.ticks++;
      this.slip=.5*this.slip+.5*Math.max(0,body[1]-speed);
      this.peak=Math.max(this.slip,this.peak);
    }
    if(this.peak<.025)return d;
    return this.residual({body,speed},surface,d);
  }
  residual({body,speed},surface,d){
    let a=0;
    for(const e of surface.faces){
      if(e.n<2||e.h<=.073||e.h>.125)continue;
      const x=e.x-surface.x;
      a=Math.max(a,Math.min(1,(.53-x)/.17,(x+.36)/.12));
    }
    if(a<=0)return d;
    this.active++;
    const e=clamp((body[0]-speed)*4,-1,1);
    const k=clamp((-body[3]*.1-.025-body[4]*(.04/.3))*7,0,1);
    const f=Math.max(0,-d[1]*2.5),r=Math.max(0,-d[4]*2.5);
    const t=Math.max(0,d[1]*2.5),u=Math.max(0,d[4]*2.5);
    const [p0,p1,v,tilt,fo,ro,fe,re,fk,rk]=this.w;
    const bias=[fo*f+fe*t,fk*f,p0+v*e+tilt*k,ro*r+re*u,rk*u,p1+v*e+tilt*k];
    const cap=[.25,.40,5,.25,.40,5];
    return d.map((x,i)=>clamp(x+a*bias[i],-cap[i],cap[i]));
  }
}
