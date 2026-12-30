// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=6c6263857a98';
import {Prism} from './prism_policy.js?v=6c6263857a98';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
