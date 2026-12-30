// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=ff81ad46d6cf';
import {Span} from './span_policy.js?v=ff81ad46d6cf';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
