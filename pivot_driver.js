// The display receives copies. HUD selections cannot affect control.
import {KeelSession} from './keel_driver.js?v=acec2f4ad3a3';
import {PivotController} from './pivot_io.js?v=acec2f4ad3a3';
import {options} from './span_policy.js?v=acec2f4ad3a3';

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
