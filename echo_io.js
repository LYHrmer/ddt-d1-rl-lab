import {KeelController} from './keel_io.js?v=03d0d88caf6f';
import {parameters} from './kite_io.js?v=03d0d88caf6f';
import {Echo} from './echo_policy.js?v=03d0d88caf6f';

function weights(net){
  const {boundary,encoder,terminal,theta }=net.nova;
  const {echo}=net;
  const vec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(Number.isFinite);
  const mat=(x,n,m)=>Array.isArray(x)&&x.length===n&&x.every(row=>vec(row,m));
  if(!vec(boundary,9)||!vec(theta,200)||!vec(terminal[0],24)||!Number.isFinite(terminal[1])||
     !mat(encoder[0],72,44)||!mat(encoder[1],72,24)||!vec(encoder[2],72)||!vec(encoder[3],72))
    throw Error('Invalid Echo weights');
  if(!echo||echo.length!==8||!mat(echo[0],48,44)||!mat(echo[1],48,16)||
     !vec(echo[2],48)||!vec(echo[3],48)||!mat(echo[4],32,60)||!vec(echo[5],32)||
     !mat(echo[6],9,32)||!vec(echo[7],9))throw Error('Invalid Echo GRU');
  return {...parameters(net),echo,nova:{boundary:boundary.slice(),encoder,terminal:terminal.slice(),theta}};
}
export class EchoController extends KeelController {
  constructor(net){super(weights(net),Echo)}
}
