// Prediction for a frozen Keel reference action. No geometry or test data.
const clip=(x,b=1)=>Math.max(-b,Math.min(b,x));
const dot=(a,b)=>a.reduce((s,z,i)=>s+z*b[i],0);
function median(values){
  values.sort((a,b)=>a-b);
  return (values[Math.floor((values.length-1)/2)]+values[Math.floor(values.length/2)])/2;
}

export function features(a,pos,v){
  const [h,d]=[0,1].map(i=>median(a.seen.map(z=>z[i])));
  const elapsed=a.start===null?0:.02*(a.tick-a.start);
  const x=a.motion(0),distance=x-pos,speed=Math.max(1,a.net.goal);
  const t=a.start===null?clip((distance-.60*speed+.016)/speed,.16):-elapsed;
  const lead=a.motion(.48+t)-x,tail=a.motion(.72+t)-x;
  const relative=distance-t*v-(.60*speed-.016);
  return [(h-.1)*30,(d-.115)*15,(speed-2.1)*4,(v-speed)*8,
    clip(a.velocity*2),a.acc*.6,lead*4,tail*4,(tail-lead)*12,clip(relative*7),
    elapsed*4,a.memory[2]*4,Math.abs(a.velocity)*2,Math.abs(a.acc)*.6,Math.abs(tail)*4,
    (tail-lead)*12*(2.1-speed)*4,clip((tail+relative)*5),clip((lead+relative)*5),a.relief];
}

export function predict(model,x){
  const z=[1,...x,...model.basis.map((row,i)=>Math.tanh(dot(row,x)+model.bias[i]))];
  return model.weights.map(row=>Math.max(0,Math.min(.14,dot(row,z))));
}
