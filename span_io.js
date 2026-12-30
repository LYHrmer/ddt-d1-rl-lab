// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=9de1faf8e293';
import {Span} from './span_policy.js?v=9de1faf8e293';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
