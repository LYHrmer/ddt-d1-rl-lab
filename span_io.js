// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=a3a00367c864';
import {Span} from './span_policy.js?v=a3a00367c864';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
