// The same packet and depth interface serves all three demonstration lanes.
// Keep training losses, sample counts and ablation tables outside control.
import {KeelController} from './keel_io.js?v=824bb051ab4b';
import {Lever} from './lever_policy.js?v=824bb051ab4b';

const heads=models=>models.map(({mu,std,layers})=>({mu,std,layers}));

function parameters(weights){
  const {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,gap,prism,span,lever}=weights;
  if(!Array.isArray(lever?.models)||!Array.isArray(lever.brakes))throw Error('Invalid Lever model');
  return {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,
    gap:{basis:gap.basis,bias:gap.bias,weights:gap.weights,mean:gap.mean},
    prism:{weights:prism.weights,ensemble:prism.ensemble.map(({mu,scale,layers})=>({mu,scale,layers}))},
    span:{weights:span.weights,bias:span.bias,reserve:span.reserve,models:heads(span.models)},
    lever:{weights:lever.weights,bias:lever.bias,reserve:lever.reserve,stop:lever.stop,
      models:heads(lever.models),brakes:heads(lever.brakes)}};
}

export class LeverController extends KeelController {
  constructor(weights){super(parameters(weights),Lever)}
}
