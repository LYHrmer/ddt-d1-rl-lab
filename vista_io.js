// The same packet and depth interface serves all three demonstration lanes.
// Keep training losses, sample counts and ablation tables outside control.
import {KeelController} from './keel_io.js?v=ff81ad46d6cf';
import {Vista} from './vista_policy.js?v=ff81ad46d6cf';

const heads=models=>models.map(({mu,std,layers})=>({mu,std,layers}));

export function parameters(weights){
  const {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,gap,prism,span,cedar,vista}=weights;
  if(!vista||!cedar||typeof cedar!=='object'||!Array.isArray(vista.reach)||
     vista.reach.length!==7||!vista.reach.every(Number.isFinite))
    throw Error('Invalid Vista model');
  const vector=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(Number.isFinite);
  for(const key of ['stop']){
    const [scale,mean,matrix,bias,out,c]=vista.heads?.[key]??[];
    if(!vector(scale,28)||!vector(mean,28)||!Array.isArray(matrix)||matrix.length!==24||
       !matrix.every(row=>vector(row,28))||!vector(bias,24)||!vector(out,24)||!Number.isFinite(c))
      throw Error('Invalid Vista head');
  }
  return {motor,balance,epoch,fk,goal,edges,scale,flow,axis,keel,vault,
    gap:{basis:gap.basis,bias:gap.bias,weights:gap.weights,mean:gap.mean},
    prism:{weights:prism.weights,ensemble:prism.ensemble.map(({mu,scale,layers})=>({mu,scale,layers}))},
    span:{weights:span.weights,bias:span.bias,reserve:span.reserve,models:heads(span.models)},
    vista:{reach:vista.reach,heads:{stop:vista.heads.stop}},cedar:{model:cedar.model,predict:cedar.predict}};
}

export class VistaController extends KeelController {
  constructor(weights){super(parameters(weights),Vista)}
}
