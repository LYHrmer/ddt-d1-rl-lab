// Deployment math for lever_value.choose. The load head predicts a reference
// row and six differences from that row, before the nonlinear transforms.
const center=[.075,.07,.10,.24,0,0,0,0,0,0,0,.07,.10,1.84,2.1,.07,0];
const scale=[.045,.045,.05,.18,1,1,1,30,1,1,1,.045,.05,.35,.2,.05,1];
const binary=[4,5,6,8,9,16];
const {min,max}=Math;
const clip=(x,r)=>max(-r,min(r,x));
const sigmoid=x=>1/(1+Math.exp(-clip(x,24)));
const dot=(row,x)=>row.reduce((sum,w,j)=>sum+w*x[j],0);
const vector=(x,k)=>Array.isArray(x)&&x.length===k&&x.every(Number.isFinite);
const round7=x=>{
  const v=x*1e7,n=Math.floor(v);
  return (v-n===.5?n+Math.abs(n%2):Math.round(v))/1e7;
};

export function validate(model,n){
  if(n!==7||!vector(model?.weights,10)||!vector(model.bias,n)||!vector(model.stop,3)||!vector(model.reserve,2))
    throw Error('Invalid Lever model');
  for(const [ensemble,dim,out] of [[model.models,72,17*n],[model.brakes,20,9]]){
    if(!Array.isArray(ensemble)||!ensemble.length)throw Error('Invalid Lever ensemble');
    for(const {mu,std,layers} of ensemble){
      if(!vector(mu,dim)||!vector(std,dim)||!std.every(s=>s>0)||!Array.isArray(layers)||!layers.length)
        throw Error('Invalid Lever normalization');
      let size=dim;
      for(const [w,b] of layers){
        if(!w.length||!vector(b,w.length)||!w.every(row=>vector(row,size)))
          throw Error('Invalid Lever layer');
        size=b.length;
      }
      if(size!==out)throw Error('Invalid Lever output');
    }
  }
}

function estimate(ensemble,x,brake){
  const dim=brake?3:17;
  const result=Array.from({length:brake?3:7},()=>Array(dim).fill(0));
  for(const {mu,std,layers} of ensemble){
    let z=x.map((v,i)=>clip((v-mu[i])/std[i],3));
    for(let l=0;l<layers.length;l++){
      const [w,b]=layers[l];
      z=w.map((row,j)=>dot(row,z)+b[j]);
      if(l+1<layers.length)z=z.map(Math.tanh);
    }
    for(const [i,row] of result.entries()){
      for(let j=0;j<dim;j++){
        let v=z[i*dim+j];
        if(brake)v=sigmoid(v);
        else{
          if(i)v+=z[j];
          if(j===7)v-=z[j];
          v=v*scale[j]+center[j];
          if(binary.includes(j))v=sigmoid(v);
        }
        row[j]+=v;
      }
    }
  }
  for(const row of result)for(let j=0;j<dim;j++)row[j]/=ensemble.length;
  return result;
}

export function evaluate(net,x,stage){
  const brake=stage==='brake';
  if((!brake&&stage!=='load')||!vector(x,brake?20:72))throw Error('Invalid Lever observation');
  const pred=estimate(brake?net.brakes:net.models,x,brake);
  if(brake){
    const [a,b,c]=net.stop;
    for(const [i,row] of pred.entries())
      row.push(2*row[0]+a*row[1]-b*row[2]+[0,-.055,-c][i]);
    pred[2][3]+=.55*a*pred[2][1];
  }else{
    const [a,b,c,d,e,f,g,h,i,j]=net.weights;
    for(const [k,row] of pred.entries()){
      for(const col of [0,1,2,15])row[col]=min(.20,max(0,row[col]));
      row[3]=max(row[3],0);
      for(const col of [1,2])row[col+10]=min(row[col],row[col+10]-net.reserve[col-1]);
      const [front,rear,calf,recover,next,complete,danger,cost,rr,cr,,lr,lc,dt,v,gap,miss]=row;
      row[10]=a*(17*min(.064,front)-22*max(.034-front,0))+
        b*(15*min(.068,rear)-rr-17*max(.023-lr,0))+
        c*(8*min(.074,calf)-cr-14*max(.022-lc,0))-
        d*recover+e*(next-.45*Math.abs(v-x[61])-.08*dt)+
        f*complete-g*danger-h*cost/25-i*miss+j*min(.075,gap)*12+net.bias[k];
    }
  }
  const rank=brake?3:10;
  let index=0;
  for(let k=1;k<pred.length;k++)if(pred[k][rank]>pred[index][rank])index=k;
  return {index,pred:pred.map(row=>row.map(round7))};
}
