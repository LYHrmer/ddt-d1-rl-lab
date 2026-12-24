// Follow-up residual on optically confirmed high risers. The observer supplies
// only local tracks. A missing following edge is evidence, not a route label.
const clip=(x,a=-1,b=1)=>Math.min(b,Math.max(a,x));
const gate=x=>clip(x,0,1);

export class Summit {
  constructor(policy){
    if(policy?.version!=='D1-summit-web-v1')throw Error('Balance policy unavailable');
    this.w=policy.parameters;
  }
  plan(e,previous,faces){
    if(!e.transfer||e.h<.074)return;
    const next=faces.some(f=>f.n>=2&&f.x-e.x>.10&&f.x-e.x<.50);
    const prior=!!previous&&e.x-previous.x<.50;
    const gap=prior?clip((e.x-previous.x-.30)/.018):0;
    const w=this.w,tail=e.tail=Number(prior&&!next);
    e.trigger[0]+=((prior?w.f:w.start)+w.gap*gap+w.end*tail)*.001;
    e.trigger[1]+=(w.r+w.trail*tail)*.001;
    e.gain[0]*=1+w.fg;
    e.gain[1]*=1+w.rg;
  }
  drive(edges,x,body,speed,out){
    let load=0,tail=0,front=0;
    for(const e of edges)if(e.tail!=null){
      const d=e.x-x;
      const weight=gate(Math.min((.54-d)/.15,(d+.36)/.15));
      load=Math.max(load,weight);
      tail=Math.max(tail,weight*e.tail);
      front=Math.max(front,gate(1-Math.abs(d-.27)/.10));
    }
    if(!load)return;
    const w=this.w;
    const angle=clip(-body[3]*.45-body[4]*.6),deficit=clip((body[0]-speed)*4);
    out[0]=clip(out[0]+w.hip*load*angle,-.25,.25);
    out[1]=clip(out[1]+w.knee*front,-.4,.4);
    out[3]=clip(out[3]+w.rear*load*angle,-.25,.25);
    out[4]=clip(out[4]+w.tip*load*angle,-.4,.4);
    const push=load*(w.bias+w.boost*deficit)+tail*w.exit;
    out[2]=clip(out[2]+push,-5,5);
    out[5]=clip(out[5]+push,-5,5);
  }
}
