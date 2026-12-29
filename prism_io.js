// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=577902dcb979';
import {Prism} from './prism_policy.js?v=577902dcb979';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
