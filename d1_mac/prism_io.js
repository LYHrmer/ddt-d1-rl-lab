// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js';
import {Prism} from './prism_policy.js';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
