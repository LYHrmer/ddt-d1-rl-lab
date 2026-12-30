// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=0e17ab2a2d74';
import {Prism} from './prism_policy.js?v=0e17ab2a2d74';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
