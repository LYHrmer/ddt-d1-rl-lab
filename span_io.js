// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=824bb051ab4b';
import {Span} from './span_policy.js?v=824bb051ab4b';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
