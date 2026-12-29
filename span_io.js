// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=e4db45e6615e';
import {Span} from './span_policy.js?v=e4db45e6615e';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
