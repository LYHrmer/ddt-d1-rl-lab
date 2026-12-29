// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=824bb051ab4b';
import {Prism} from './prism_policy.js?v=824bb051ab4b';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
