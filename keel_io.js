// No terrain, mesh IDs, body transforms, simulator handles or scoring events.
import {Keel} from './keel_policy.js?v=03d0d88caf6f';
import {KeelEstimator} from './keel_sensor.js?v=03d0d88caf6f';
import {detect,roi} from './axis_vision.js?v=03d0d88caf6f';

export class KeelController {
  constructor(weights,Policy=Keel){
    this.est=new KeelEstimator(1);
    this.policy=new Policy(structuredClone(weights));
    this.hud={};
  }

  sample(data){
    this.est.push(KeelEstimator.sample(data));
  }

  command(readDepth,stop=false){
    const p=this.policy,e=this.est;
    let view=null;
    if(!p.veto&&p.tick%3===0){
      // Both gravity alignment and obstacle detection use the same exposure.
      const z=e.correctDepth(readDepth(roi));
      view=detect(spec=>spec===roi?z:readDepth(spec),e.rot,this.hud);
      this.hud.distance=view?.distance??null;
    }
    if(stop&&!p.veto)p.reason='manual';
    return p.update(view,e.travel[0],e.speed,e.rot,e.gyro,e.q,e.rate,e.travel[1],e.velocity[1]);
  }
}
