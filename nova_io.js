import {KeelController} from './keel_io.js?v=9de1faf8e293';
import {parameters} from './kite_io.js?v=9de1faf8e293';
import {Nova} from './nova_policy.js?v=9de1faf8e293';

function weights(net){
  const {boundary,encoder,terminal,theta}=net.nova;
  const vec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(Number.isFinite);
  const mat=(x,n,m)=>Array.isArray(x)&&x.length===n&&x.every(row=>vec(row,m));
  if(!vec(boundary,9)||!vec(theta,200)||!vec(terminal[0],24)||!Number.isFinite(terminal[1])||
     !mat(encoder[0],72,44)||!mat(encoder[1],72,24)||!vec(encoder[2],72)||!vec(encoder[3],72))
    throw Error('Invalid Nova weights');
  return {...parameters(net),nova:{boundary,encoder,terminal,theta}};
}
export class NovaController extends KeelController {
  constructor(net){super(weights(net),Nova)}
}
