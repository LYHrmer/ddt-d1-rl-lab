// The display receives copies. HUD selections cannot affect control.
import {KeelSession} from './keel_driver.js?v=824bb051ab4b';
import {PivotController} from './pivot_io.js?v=824bb051ab4b';
import {options} from './span_policy.js?v=824bb051ab4b';

export class PivotSession extends KeelSession {
  constructor(M,robot,terrain,weights,now){
    super(M,robot,terrain,weights,now,PivotController);
  }

  drive(...args){
    const frame=super.drive(...args);
    const p=this.controller.policy;
    frame.span={options:options.map(row=>row.slice()),plans:structuredClone(p.plans),forecasts:p.events.map(event=>({
      start:event.start,initial:structuredClone(event.early),revised:structuredClone(event.decision)
    }))};
    frame.pivot={effects:structuredClone(p.effects),stopTrace:p.stopTrace.map(row=>row.slice()),
      decisions:structuredClone(p.decisionLog),cut:p.extra.cut??null};
    return frame;
  }
}
