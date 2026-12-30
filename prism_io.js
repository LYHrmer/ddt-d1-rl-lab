// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=ff81ad46d6cf';
import {Prism} from './prism_policy.js?v=ff81ad46d6cf';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
