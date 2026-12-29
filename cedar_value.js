// Encoder-derived actuator bounds. Joint commands below are offsets to rest
// for hip, thigh and knee; wheel commands are desired angular rates.
const clip=(v,b=1)=>Math.max(-b,Math.min(b,v));
const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
export const LIMIT=[.25,.25,.4,34], REST=[0,.8,-1.5,0], TORQUE=[80,80,80,4], GAIN=[450,450,450,.5];
export const RANGE=TORQUE.map((v,j)=>v/GAIN[j]),SIGN=[-1,1,-1,1];

export function targets({delta,legs,steer}){
  return Array.from({length:16},(_,i)=>{
    const k=i>>2,j=i%4;
    return clip(j<3?legs[3*k+j]:delta[k<2?2:5]+SIGN[k]*steer,LIMIT[j]);
  });
}

export function neutral(q,rate){
  return Array.from(q,(v,j)=>j%4===3?rate[j]:v-REST[j%4]+rate[j]*(12/450));
}

export function design(q,rate,last){
  const z=neutral(q,rate);
  return SIGN.map((_,k)=>{
    const i=k*4;
    return [1,q[i],q[i+1]-REST[1],q[i+2]-REST[2],
      ...Array.from(rate.slice(i,i+4),v=>v*.02),
      last[i],last[i+1],last[i+2],last[i+3]*.03,
      ...RANGE.map((r,j)=>clip((last[i+j]-z[i+j])/r))];
  });
}

export function estimate(model,q,rate,last){
  const x=design(q,rate,last);
  return neutral(q,rate).map((b,j)=>b+dot(x[j>>2],model[j%4]));
}

export const NX=52, NH=16, NY=15;
const DECAY=Array.from({length:NH},(_,j)=>j<6 ? .50 : j<11 ? .16 : .036);
export const AMPLITUDE=[.036,.05,.071,.092,9,9,1.5,.023];

function valid(rows,n,m){
  return Array.isArray(rows)&&rows.length===n&&rows.every(row=>
    Array.isArray(row)&&row.length===m&&row.every(Number.isFinite));
}

export function weights({model,predict}){
  if(!Array.isArray(model)||model.length!==3||!valid(model[0],NH,NX)||
      !valid(model[1],NH,NH)||!valid(model[2],NY,NX+NH)||!valid(predict,4,16))
    throw Error('Invalid Cedar parameter shapes or values');
  return model;
}

export function step([a,b,c],x,h){
  const state=h.map((v,j)=>v+DECAY[j]*(Math.tanh(dot(a[j],x)+dot(b[j],h))-v));
  const context=[...x,...state];
  return [state,c.map(row=>dot(row,context))];
}

const signed=(x,lo,hi)=>x*Math.max(0,x>=0?hi:-lo);

// Preserve a saturated reference verbatim. Grant the actor only the remaining
// joint travel, estimated torque and steering authority in each direction.
export function project({delta,legs,steer},center,levels,amp){
  const base=targets({delta,legs,steer});
  const raw=levels.map((v,j)=>amp[j]*v);
  const lo=[],hi=[],out=[],d=delta.slice();
  for(let i=0;i<16;i++){
    const j=i%4;
    const lower=Math.max(-LIMIT[j],center[i]-RANGE[j])-base[i];
    const upper=Math.min(LIMIT[j],center[i]+RANGE[j])-base[i];
    const live=lower<=0&&upper>=0;
    lo[i]=live?lower:0;
    hi[i]=live?upper:0;
    if(j===3)continue;
    let change=0;
    if(j){
      const k=2*(j-1)+(i>>3);
      change=signed(levels[k],Math.max(-amp[k],lo[i]),Math.min(amp[k],hi[i]));
      if(j===2)change+=signed(SIGN[i>>2]*levels[7],Math.max(-amp[7],lo[i]-change),
        Math.min(amp[7],hi[i]-change));
    }
    out.push(base[i]+change);
  }
  // The common wheel corrections must fit both wheels of each axle.
  // Compute the remaining interval of the differential after those changes.
  if(SIGN.every((s,j)=>Math.abs(delta[j<2?2:5]+s*steer)<=34)){
    let bottom=Math.max(-amp[6],-4-steer),top=Math.min(amp[6],4-steer);
    for(let k=0;k<2;k++){
      const j=k+4,L=8*k+3,R=L+4;
      const a=signed(levels[j],Math.max(lo[L],lo[R],-amp[j]),Math.min(hi[L],hi[R],amp[j]));
      d[2+3*k]+=a;
      bottom=Math.max(bottom,lo[R]-a,a-hi[L]);
      top=Math.min(top,hi[R]-a,a-lo[L]);
    }
    steer+=signed(levels[6],bottom,top);
  }
  const cmd={delta:d,legs:out,steer},issued=targets(cmd);
  const applied=issued.map((v,i)=>v-base[i]);
  const mean=i=>(applied[i]+applied[i+4])*.5;
  const diff=i=>SIGN.reduce((s,v,k)=>s+v*applied[i+4*k],0)*.25;
  const u=[mean(1),mean(9),mean(2),mean(10),mean(3),mean(11),diff(3),diff(2)];
  return {cmd,base,issued,raw,u};
}
