// Identical IMU / encoders, optical preprocessing and actuator timing.
import {KeelController} from './keel_io.js?v=6c6263857a98';
import {Span} from './span_policy.js?v=6c6263857a98';

export class SpanController extends KeelController {
  constructor(weights){super(weights,Span)}
}
