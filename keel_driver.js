// Reuse Axis physics. Telemetry below is strictly read-only, never observed
// by the estimator or the policy. Full stop is still a failed traversal.
import {AxisSession} from './axis_driver.js?v=824bb051ab4b';
import {KeelController} from './keel_io.js?v=824bb051ab4b';

export class KeelSession extends AxisSession {
  constructor(M,robot,terrain,weights,now,Controller=KeelController){
    super(M,robot,terrain,weights,now,Controller);
    const {sim,ids}=this,{m,d}=sim;
    const bodies=new Set(ids.map(i=>m.geom_bodyid[i]));
    const parts=[];
    for(let i=0;i<m.ngeom;i++){
      if(m.geom_bodyid[i]&&!bodies.has(m.geom_bodyid[i])&&
        ((m.geom_contype[i]&m.geom_conaffinity[ids[0]])||
         (m.geom_conaffinity[i]&m.geom_contype[ids[0]])))parts.push(i);
    }
    if(!sim.wheels.every(i=>parts.includes(i)))throw Error('Keel 制动检测缺少轮部几何体');
    // Check every 2 ms during braking, including the stationary tail. The
    // minimum here is a scoring measurement, not a predicted stopping bound.
    sim.brakeSample=()=>{
      this.gap??=5;
      for(const rail of ids)for(const i of parts)
        this.gap=Math.min(this.gap,M.mj_geomDistance(m,d,i,rail,5,null));
    };
  }

  drive(...args){
    const frame=super.drive(...args);
    if(this.controller.policy.veto)this.sim.brakeSample();
    const {policy:p,est:e}=this.controller;
    frame.challenge=this.spec.challenge;
    frame.keel={bound:p.bound??null,closing:p.closing??null,
      fixes:e.fixes,rolls:e.rolls,gap:this.gap??null};
    return frame;
  }
}
