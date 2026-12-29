// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js';
import {Span} from './span_policy.js';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
