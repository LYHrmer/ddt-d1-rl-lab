import {KeelController} from './keel_io.js?v=6c6263857a98';
import {parameters} from './kite_io.js?v=6c6263857a98';
import {Apex} from './apex_policy.js?v=6c6263857a98';

function weights(net){
  const {center,scale,actions,heads,blend,smooth}=net.apex;
  const vec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(Number.isFinite);
  const mat=(x,n,m)=>Array.isArray(x)&&x.length===n&&x.every(row=>vec(row,m));
  if(typeof smooth!=="boolean"||!vec(center,19)||!vec(scale,19)||!mat(actions,7,4)||!vec(blend,2)||heads.length!==6||
     !heads.every(([w,b,u,c,v,d])=>mat(w,32,19)&&vec(b,32)&&mat(u,32,32)&&vec(c,32)&&mat(v,49,32)&&vec(d,49)))
    throw Error('Invalid Apex weights');
  return {...parameters(net),apex:{center,scale,actions,heads,blend,smooth}};
}
export class ApexController extends KeelController {
  constructor(net){super(weights(net),Apex)}
}
