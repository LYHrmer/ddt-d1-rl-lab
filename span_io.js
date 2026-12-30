// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=0e17ab2a2d74';
import {Span} from './span_policy.js?v=0e17ab2a2d74';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
