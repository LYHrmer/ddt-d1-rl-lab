// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=03d0d88caf6f';
import {Span} from './span_policy.js?v=03d0d88caf6f';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
