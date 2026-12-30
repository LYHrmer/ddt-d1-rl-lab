// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=9de1faf8e293';
import {Prism} from './prism_policy.js?v=9de1faf8e293';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
