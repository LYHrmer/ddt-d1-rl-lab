// Match prism_value.predict, rank and decide for the deployed ensemble.
const offset=[.055,.072,.115,.096,.08,1120,0,0,0,0,0,.055,.072,.115,.096];
const scale=[.040,.05,.045,.054,.06,110,1,1,1,1,1,.040,.05,.045,.054];
const clip=(x,b)=>Math.max(-b,Math.min(b,x));
const dot=(row,x)=>row.reduce((sum,w,j)=>sum+w*x[j],0);
const round8=x=>{
  const v=x*1e8,n=Math.floor(v);
  return (v-n===.5?n+Math.abs(n%2):Math.round(v))/1e8;
};

export function validate(model,n){
  const vector=(x,k)=>Array.isArray(x)&&x.length===k&&x.every(Number.isFinite);
  if(!Array.isArray(model?.ensemble)||!model.ensemble.length||!vector(model.weights,7))
    throw Error('Invalid Prism model');
  for(const {mu,scale:std,layers} of model.ensemble){
    if(!vector(mu,40)||!vector(std,40)||!std.every(v=>v>0)||layers?.length!==3)
      throw Error('Invalid Prism normalization');
    let size=mu.length;
    for(const [w,b] of layers){
      if(!w.length||!vector(b,w.length)||!w.every(row=>vector(row,size)))
        throw Error('Invalid Prism layer');
      size=b.length;
    }
    if(size!==15*n)throw Error('Invalid Prism option count');
  }
}

function predict(ensemble,x,n){
  const sums=Array.from({length:n},()=>Array(15).fill(0));
  for(const {mu,scale:std,layers} of ensemble){
    let a=x.map((v,i)=>clip((v-mu[i])/std[i],3));
    for(const [i,[w,b]] of layers.entries()){
      const last=i===layers.length-1;
      a=w.map((row,j)=>{
        const z=dot(row,a)+b[j];
        return last?z:Math.tanh(z);
      });
    }
    if(a.length!==n*15)throw Error('Invalid Prism output size');
    for(const [i,row] of sums.entries())for(let j=0;j<15;j++){
      const z=a[15*i+j]*scale[j]+offset[j];
      row[j]+=j>=6&&j<=10?1/(1+Math.exp(-clip(z,25))):z;
    }
  }
  for(const row of sums){
    for(let j=0;j<15;j++)row[j]/=ensemble.length;
    row[4]=Math.max(0,row[4]);
    for(let j=0;j<4;j++){
      row[j]=Math.max(0,Math.min(.20,row[j]));
      row[11+j]=Math.max(0,Math.min(row[j],row[11+j]));
    }
  }
  return sums;
}

export function evaluate(model,x,n){
  if(x.length!==40||!x.every(Number.isFinite)||!model.ensemble?.length||
    model.weights?.length!==7)throw Error('Invalid Prism input');
  const [a,b,c,d,e,f,g]=model.weights;
  let index=0,best=-Infinity;
  const pred=predict(model.ensemble,x,n).map((r,i)=>{
    const gap=Math.min(...r.slice(0,4)),lower=Math.min(...r.slice(11));
    const risk=r[6]+r[7]+r[8]+r[9];
    const score=-a*r[10]-b*risk-c*Math.max(0,.028-lower)*25+d*Math.min(lower,.054)*14+
      e*Math.min(gap,.068)*14-f*r[4]*5-g*(r[5]-1100)*.01;
    if(!Number.isFinite(score))throw Error('Invalid Prism action score');
    // Select before rounding. The diagnostics preserve the first maximum.
    if(score>best){best=score;index=i}
    return [...r.slice(0,11),score,...r.slice(11)].map(round8);
  });
  return {index,pred};
}
