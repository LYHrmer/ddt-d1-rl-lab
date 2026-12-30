// The same packet and depth interface serves all three demonstration lanes.
// Keep training losses, sample counts and ablation tables outside control.
import {KeelController} from './keel_io.js?v=6c6263857a98';
import {Cedar} from './cedar_policy.js?v=6c6263857a98';

const heads=models=>models.map(({mu,std,layers})=>({mu,std,layers}));

function parameters(weights){
  const {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,gap,prism,span,cedar}=weights;
  if(!cedar||typeof cedar!=='object')
    throw Error('Invalid Cedar model');
  return {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,
    gap:{basis:gap.basis,bias:gap.bias,weights:gap.weights,mean:gap.mean},
    prism:{weights:prism.weights,ensemble:prism.ensemble.map(({mu,scale,layers})=>({mu,scale,layers}))},
    span:{weights:span.weights,bias:span.bias,reserve:span.reserve,models:heads(span.models)},
    cedar:{model:cedar.model,predict:cedar.predict}};
}

export class CedarController extends KeelController {
  constructor(weights){super(parameters(weights),Cedar)}
}
