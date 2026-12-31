// The pose tape and clipped joint targets below are display-only.
import {KeelSession} from './keel_driver.js';
import {ForgeController} from './forge_io.js';
import {targets} from './axis_io.js';
class Meter extends ForgeController {
  constructor(weights){super(weights);this.rows=[]}
  command(...args){
    const cmd=super.command(...args),p=this.policy,a=targets(cmd);
    this.rows.push({tick:p.tick,stage:p.stage,forgeLead:p.forgeLead,intent:p.intent,margin:p.margin,release:p.release,risk:p.signal,trim:p.reduce,
      motor:[0,8].flatMap(j=>[1,2,3].map(k=>(a[j+k]+a[j+k+4])*.5))});
    return cmd;
  }
}
export class ForgeSession extends KeelSession {
  constructor(M,robot,terrain,weights,now){
    super(M,robot,terrain,weights,now,Meter);
    this.poses=[];
  }
  advance(){
    const {bodies,x,y,z,roll,pitch,yaw,geoms}=this.state,deg=180/Math.PI;
    this.poses.push({bodies,x,y,z,roll:roll*deg,pitch:pitch*deg,yaw:yaw*deg,
      railX:this.ids.map(i=>geoms[i].pos[0]),t:this.poses.length*.02});
    super.advance();
  }
  drive(...args){
    const f=super.drive(...args);
    f.kite=this.controller.rows.slice();
    if(this.terminal)f.cedarPoses=this.poses;
    return f;
  }
}
