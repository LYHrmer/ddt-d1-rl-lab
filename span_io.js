// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=782215519601';
import {Span} from './span_policy.js?v=782215519601';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
