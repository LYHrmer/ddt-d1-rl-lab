// 50 Hz, applied once after the learned jump command table.
const gains=[0.2069002,0.0503985,0.7833591,0.0375841,0.3888364,-0.8543377,1.0724255,-0.0018769,0.0157685,0.0318101,-0.4156301,-0.3721624,0.5076215,0.0157987,0.7732535,0.0178236,-0.8150192,-0.2753885,0.014437,0.0115528,-0.0148623,-0.0311308,-0.0052407,0.0121112,-0.009267,-0.0241687,0.0146119,-0.029451,-0.0028827,0.0097756];
const clip=(v,lim)=>Math.min(lim,Math.max(-lim,v));
const originalGains=gains;
export function balanceAction(frame,pitch,roll,gyro,action,gains=originalGains){
  if(frame==null||frame<31||frame>=49)return action;
  const j=frame<35?0:frame<40?6:12;
  const [kp,kd,rp,rd,thigh,lateral]=gains.slice(j,j+6);
  const decay=Math.min(1,(49-frame)/4);
  const front=clip(kp*pitch+kd*gyro[1]+gains[24+Math.floor((frame-31)/3)],.105)*decay;
  const right=clip(rp*roll+rd*gyro[0],.105)*decay;
  const common=gains[18+Math.floor((frame-31)/3)]*decay;
  const legs=Array.from(action.legs);
  for(let i=0;i<4;i++){
    const x=i<2?front:-front,y=i%2?right:-right;
    legs[3*i+1]=clip(legs[3*i+1]+thigh*x+lateral*y,.25);
    legs[3*i+2]=clip(legs[3*i+2]+common+x+y,.40);
  }
  return {...action,legs};
}
