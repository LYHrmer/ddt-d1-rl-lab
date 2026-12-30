import {KeelController} from './keel_io.js?v=ff81ad46d6cf';
import {Kite} from './kite_policy.js?v=ff81ad46d6cf';

export function parameters({motor,balance,fk,goal,flow,keel,vault,gap,kite}){
  const vec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(Number.isFinite);
  const matrix=(x,n,m)=>Array.isArray(x)&&x.length===n&&x.every(row=>vec(row,m));
  const [a,b,c,d,e,f,g,h]=kite?.body??[];
  const [scale,mean,w,bias,out,offset]=kite?.stop??[];
  if(!matrix(a,192,22)||!matrix(b,192,64)||!vec(c,192)||!vec(d,192)||!matrix(e,64,86)||
     !vec(f,64)||!matrix(g,7,64)||!vec(h,7)||!vec(kite.reach,7)||!matrix(kite.adjust,6,65)||
     !matrix(kite.route,4,10)||!vec(scale,28)||!vec(mean,28)||!matrix(w,24,28)||
     !vec(bias,24)||!vec(out,24)||!Number.isFinite(offset))throw Error('Invalid Kite weights');
  return {motor,balance,fk,goal,flow,keel,vault,gap,kite};
}
export class KiteController extends KeelController {
  constructor(weights){super(parameters(weights),Kite)}
}
