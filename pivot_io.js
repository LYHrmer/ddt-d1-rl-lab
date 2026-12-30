// The same packet and depth interface serves all three demonstration lanes.
// Keep training losses, sample counts and ablation tables outside control.
import {KeelController} from './keel_io.js?v=ff81ad46d6cf';
import {Pivot} from './pivot_policy.js?v=ff81ad46d6cf';

const heads=models=>models.map(({mu,std,layers})=>({mu,std,layers}));

function parameters(weights){
  const {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,gap,prism,span,pivot}=weights;
  if(!pivot||typeof pivot!=='object'||('critic' in pivot&&!Array.isArray(pivot.critic)))
    throw Error('Invalid Pivot model');
  return {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,
    gap:{basis:gap.basis,bias:gap.bias,weights:gap.weights,mean:gap.mean},
    prism:{weights:prism.weights,ensemble:prism.ensemble.map(({mu,scale,layers})=>({mu,scale,layers}))},
    span:{weights:span.weights,bias:span.bias,reserve:span.reserve,models:heads(span.models)},
    pivot:{w:pivot.w,threshold:pivot.threshold,brake:pivot.brake,
      ...('critic' in pivot?{cut:pivot.cut,
         critic:pivot.critic.map(({mu,scale,layers})=>({mu,scale,layers}))}:{}),
      ...('stopping' in pivot?{stopping:pivot.stopping}:{})}};
}

export class PivotController extends KeelController {
  constructor(weights){super(parameters(weights),Pivot)}
}
