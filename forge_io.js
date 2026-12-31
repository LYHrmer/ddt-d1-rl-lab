import {KeelController} from './keel_io.js?v=03d0d88caf6f';
import {parameters} from './kite_io.js?v=03d0d88caf6f';
import {Forge} from './forge_policy.js?v=03d0d88caf6f';

function weights(net){
  const {boundary,encoder,terminal,theta }=net.nova;
  const {forge}=net;
  const vec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(Number.isFinite);
  const mat=(x,n,m)=>Array.isArray(x)&&x.length===n&&x.every(row=>vec(row,m));
  if(!vec(boundary,9)||!vec(theta,200)||!vec(terminal[0],24)||!Number.isFinite(terminal[1])||
     !mat(encoder[0],72,44)||!mat(encoder[1],72,24)||!vec(encoder[2],72)||!vec(encoder[3],72))
    throw Error('Invalid Forge weights');
  if(!forge||!mat(forge.power,2,12)||!mat(forge.centers,14,64)||!vec(forge.width,14)||!forge.width.every(n=>n>0)||
     !vec(forge.weights,130)||!mat(forge.latent,6,173)||!vec(forge.refine,105)||
     !mat(forge.response,3,26)||!vec(forge.reach,25))throw Error('Invalid Forge decoder');
  return {...parameters(net),forge,nova:{boundary:boundary.slice(),encoder,terminal:terminal.slice(),theta}};
}
export class ForgeController extends KeelController {
  constructor(net){super(weights(net),Forge)}
}
