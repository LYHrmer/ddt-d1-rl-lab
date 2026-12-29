// The display receives copies. HUD selections cannot affect control.
import {KeelSession} from './keel_driver.js?v=824bb051ab4b';
import {LeverController} from './lever_io.js?v=824bb051ab4b';
import {options} from './span_policy.js?v=824bb051ab4b';
import {options as corrections} from './lever_policy.js?v=824bb051ab4b';

export class LeverSession extends KeelSession {
  constructor(M,robot,terrain,weights,now){
    super(M,robot,terrain,weights,now,LeverController);
  }

  drive(...args){
    const frame=super.drive(...args);
    const p=this.controller.policy;
    frame.span={options:options.map(row=>row.slice()),plans:structuredClone(p.plans),forecasts:p.events.map(event=>({
      start:event.start,initial:structuredClone(event.early),revised:structuredClone(event.decision)
    }))};
    frame.lever={options:corrections.map(row=>row.slice()),effects:structuredClone(p.effects),
      executed:p.executed.slice()};
    return frame;
  }
}
