// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=e4db45e6615e';
import {Prism} from './prism_policy.js?v=e4db45e6615e';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
