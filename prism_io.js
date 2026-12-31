// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=03d0d88caf6f';
import {Prism} from './prism_policy.js?v=03d0d88caf6f';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
