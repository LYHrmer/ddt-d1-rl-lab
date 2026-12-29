// Same physical simulator, score-only contact audit and latched stop as Keel.
import {KeelSession} from './keel_driver.js?v=824bb051ab4b';
import {VaultController} from './vault_io.js?v=824bb051ab4b';

export class VaultSession extends KeelSession {
  constructor(M,robot,terrain,weights,now){
    super(M,robot,terrain,weights,now,VaultController);
    this.forecasts=[];
  }

  advance(){
    super.advance();
    // Keep the sensor-only forecast on screen after the policy clears its
    // track. Capture all control ticks, including those between render frames.
    const p=this.controller.policy;
    if(p.start===null||!p.gaps)return;
    if(this.forecasts.at(-1)?.start!==p.start)
      this.forecasts.push({start:p.start,initial:p.gaps.slice()});
    this.forecasts.at(-1).revised=p.gaps.slice();
  }

  drive(...args){
    const frame=super.drive(...args);
    frame.vault={gaps:this.controller.policy.gaps?.slice()??null,
      forecasts:this.forecasts.map(f=>({start:f.start,initial:f.initial.slice(),revised:f.revised.slice()}))};
    return frame;
  }
}
