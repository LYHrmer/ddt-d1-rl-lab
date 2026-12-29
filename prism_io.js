// Identical readouts, estimation, optical preprocessing and actuator queue.
import {KeelController} from './keel_io.js?v=a3a00367c864';
import {Prism} from './prism_policy.js?v=a3a00367c864';

export class PrismController extends KeelController {
  constructor(weights){super(weights,Prism)}
}
