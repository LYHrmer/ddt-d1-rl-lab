// The plant and scorer are shared. The controller receives sensor packets only.
import {KeelSession} from './keel_driver.js?v=ff81ad46d6cf';
import {SpanController} from './span_io.js?v=ff81ad46d6cf';
import {options} from './span_policy.js?v=ff81ad46d6cf';

export class SpanSession extends KeelSession {
  constructor(M,robot,terrain,weights,now){
    super(M,robot,terrain,weights,now,SpanController);
  }

  drive(...args){
    const frame=super.drive(...args);
    const p=this.controller.policy;
    frame.span={options:options.map(row=>row.slice()),plans:structuredClone(p.plans),forecasts:p.events.map(event=>({
      start:event.start,initial:structuredClone(event.early),revised:structuredClone(event.decision)
    }))};
    return frame;
  }
}
