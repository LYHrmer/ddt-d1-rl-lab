// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=acec2f4ad3a3';
import {Span} from './span_policy.js?v=acec2f4ad3a3';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
