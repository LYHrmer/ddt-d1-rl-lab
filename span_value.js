// Sensor-prefix inference for the deployed Span model. The dense decoder
// produces a separate 24-step predicted readout trajectory for each action.
const center=[0,0,0,0,0,0,2110,.16,.08,0,0];
const scale=[1,1,1,1,1,1,260,.12,.06,1,1];
for(let t=0;t<24;t++){
  center.push(0,0,0,0,0,0,2.1,0);
  scale.push(.08,.1,.055,1,1.5,.55,.55,.19);
  for(let leg=0;leg<4;leg++){
    center.push(0,.8,-1.54,28);
    scale.push(.04,.19,.31,7);
  }
}
const clip=(x,b)=>Math.max(-b,Math.min(b,x));
function round7(x){
  const y=x*1e7,n=Math.floor(y);
  return (y-n===.5?n+Math.abs(n%2):Math.round(y))/1e7;
}

export function validate(model,n=7){
  const vector=(x,k)=>Array.isArray(x)&&x.length===k&&x.every(Number.isFinite);
  if(!Array.isArray(model?.models)||!model.models.length||!vector(model.weights,10)||
     !Number.isFinite(model.reserve)||model.bias?.length!==3||!model.bias.every(row=>vector(row,6))||n!==7)throw Error('Invalid Span model');
  for(const {mu,std,layers} of model.models){
    if(!vector(mu,87)||!vector(std,87)||!std.every(v=>v>0)||layers?.length!==4)
      throw Error('Invalid Span normalization');
    let width=mu.length;
    for(const [i,[w,b]] of layers.entries()){
      if(i===3)width/=n;
      if(!w.length||!vector(b,w.length)||!w.every(row=>vector(row,width)))throw Error('Invalid Span layer');
      width=b.length;
    }
    if(width!==center.length)throw Error('Invalid Span output count');
  }
}

function dense(row,x,k=0){
  let sum=0;
  for(let i=0;i<row.length;i++)sum+=row[i]*x[k+i];
  return sum;
}

function estimate(models,x){
  const votes=Array.from({length:7},()=>Array(center.length).fill(0));
  for(const {mu,std,layers} of models){
    let z=x.map((v,i)=>clip((v-mu[i])/std[i],3));
    for(const [w,b] of layers.slice(0,3))
      z=w.map((row,i)=>Math.tanh(dense(row,z)+b[i]));
    const [w,b]=layers[3],dim=z.length/7;
    for(const [k,sum] of votes.entries()){
      for(let i=0;i<center.length;i++){
        const v=(dense(w[i],z,k*dim)+b[i])*scale[i]+center[i];
        sum[i]+=i<6||i===9||i===10?1/(1+Math.exp(-clip(v,24))):v;
      }
    }
  }
  return votes.map(row=>{
    for(let i=0;i<row.length;i++)row[i]/=models.length;
    row[7]=Math.max(0,row[7]);
    row[8]=Math.max(0,Math.min(.20,row[8]));
    const path=Array.from({length:24},(_,i)=>row.slice(11+24*i,35+24*i));
    return {p:row.slice(0,11),path};
  });
}

export function evaluate(model,x){
  if(x.length!==87||!x.every(Number.isFinite))throw Error('Invalid Span sensor input');
  const [a,b,c,d,e,f,g,h,i,j]=model.weights;
  const estimates=estimate(model.models,x);
  const stage=x.indexOf(Math.max(...x.slice(0,3)));
  const allowed=x[26]<2||x[19]>.14?6:7;
  let index=0,best=-Infinity;
  const pred=estimates.map(({p,path},k)=>{
    let peak=0,rate=0,lift=0;
    for(const r of path){
      peak=Math.max(peak,Math.abs(r[1]));
      rate=Math.max(rate,Math.abs(r[4]));
      const knee=Math.abs(r[10]+r[14]-r[18]-r[22])*.5;
      lift=Math.max(lift,knee*(.35+Math.abs(r[4])));
    }
    const speed=path.at(-1)[6];
    let score=a*p[0]+.22*p[9]+b*p[10]+c*p[1]-d*(p[2]+1.6*p[3])-e*p[4]-
      f*(p[5]+24*Math.max(0,.020+model.reserve-p[8]))-g*(p[6]-2110)*.01-
      h*(peak*4+rate*.23)-i*lift-j*Math.abs(speed-x[3]);
    // A learned stop needs at least two recent observations. The inherited
    // emergency guard continues to run independently of this score.
    if(k<6)score+=model.bias[stage][k];
    else score=c*p[1]-d*(p[2]+1.6*p[3])-.95*Math.max(0,2-x[25]);
    if(k>=allowed)score=-100;
    if(!Number.isFinite(score))throw Error('Invalid Span action score');
    if(k<allowed&&score>best){best=score;index=k}
    return [...p,peak,rate,speed,score].map(round7);
  });
  return {index,path:estimates[index].path.map(row=>row.map(round7)),pred};
}
