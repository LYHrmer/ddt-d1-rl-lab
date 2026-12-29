// Reuse Keel's physics, readouts and independent post-stop scoring.
import {KeelSession} from './keel_driver.js?v=577902dcb979';
import {PrismController} from './prism_io.js?v=577902dcb979';
import {options} from './prism_policy.js?v=577902dcb979';

export class PrismSession extends KeelSession {
  constructor(M,robot,terrain,weights,now){
    super(M,robot,terrain,weights,now,PrismController);
  }

  drive(...args){
    const frame=super.drive(...args);
    // Copy both inferences from the controller log. Render cadence cannot
    // change the selected action or skip the load-to-decision transition.
    frame.prism={options:options.map(row=>row.slice()),forecasts:this.controller.policy.events.map(e=>({
      start:e.start,initial:structuredClone(e.early),revised:structuredClone(e.decision)
    }))};
    return frame;
  }
}
