// Inference only. Mirror the two time scales in pivot_value.py.
const NX=36, NY=11;
export const NH=12;
const vector=(row,n)=>Array.isArray(row)&&row.length===n&&row.every(Number.isFinite);
const dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0);

export function unpack(model){
  const {w,threshold,brake}=model??{};
  if(!Number.isFinite(threshold)||!vector(w,NH*NX+NH*NH+NY*(NX+NH))||
     !Array.isArray(brake)||brake.length!==3||!brake.every(row=>vector(row,4)))
    throw Error('Invalid Pivot model');
  if('stopping' in model&&(!Array.isArray(model.stopping)||model.stopping.length!==2||
     !model.stopping.every(row=>vector(row,8))))throw Error('Invalid Pivot model');
  if('critic' in model){
    if(!Number.isFinite(model.cut)||!Array.isArray(model.critic)||!model.critic.length)
      throw Error('Invalid Pivot critic');
    for(const {mu,scale,layers} of model.critic){
      let size=NX+NH;
      if(!vector(mu,size)||!vector(scale,size)||!scale.every(x=>x>0)||!layers?.length)
        throw Error('Invalid Pivot critic normalization');
      for(const [weights,bias] of layers){
        if(!weights.length||!weights.every(row=>vector(row,size))||!vector(bias,weights.length))
          throw Error('Invalid Pivot critic layer');
        size=bias.length;
      }
      if(size!==1&&size!==2)throw Error('Invalid Pivot critic output');
    }
  }
  let i=0;
  const matrix=(n,k)=>Array.from({length:n},()=>{
    const row=w.slice(i,i+k);
    i+=k;
    return row;
  });
  return {a:matrix(NH,NX),b:matrix(NH,NH),c:matrix(NY,NX+NH)};
}

export function step({a,b,c},x,h){
  const next=h.map((v,j)=>{
    const target=Math.tanh(dot(a[j],x)+dot(b[j],h));
    return v+(target-v)*(j<6 ? .38 : .085);
  });
  const joined=x.concat(next);
  return [next,c.map(row=>dot(row,joined))];
}

export function critic(models,inputs){
  let sum=0;
  for(const {mu,scale,layers} of models){
    let z=inputs.map((v,j)=>Math.min(3,Math.max(-3,(v-mu[j])/scale[j])));
    for(const [weights,bias] of layers)z=weights.map((row,j)=>Math.tanh(dot(row,z)+bias[j]));
    // Legacy single head, or a matched pair for preload and next sight.
    sum+=z.length===1||inputs[1]>=.5?z[0]:z[1];
  }
  return sum/models.length;
}

export const approach=(brake,z)=>brake.map(row=>dot(row,z));
