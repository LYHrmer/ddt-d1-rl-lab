// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=acec2f4ad3a3';
import {Prism} from './prism_policy.js?v=acec2f4ad3a3';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
