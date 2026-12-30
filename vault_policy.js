// Sensor-only residual action head. Match vault_policy.Vault in deployment.
import {Keel,fit} from './keel_policy.js?v=9de1faf8e293';
import {features,predict} from './vault_gap.js?v=9de1faf8e293';

const clip=x=>Math.min(1,Math.max(-1,x));

export class Vault extends Keel {
  constructor(net){
    super(net);
    if(net.vault.length!==72||!net.vault.every(Number.isFinite))throw Error('Invalid Vault weights');
    this.base=this.net.axis.slice();
    this.early=[];
    this.preview=[];
    this.compression=this.preload;
    this.gaps=null;
    this.u=Array(12).fill(0);
  }

  choose(pos,v){
    if(this.seen.length<5||!this.track.length)return;
    const {gap,vault,goal}=this.net;
    if(this.start===null||this.phase<15)this.gaps=predict(gap,features(this,pos,v));
    if(!this.gaps)return;
    const z=[1,clip(2.5*this.velocity),clip((gap.mean[0]-this.gaps[0])*24),
      clip((gap.mean[1]-this.gaps[1])*24),clip(this.memory[2]*6),clip((goal-2.1)*5)];
    for(let j=0;j<12;j++)
      this.u[j]=Math.tanh(z.reduce((s,value,i)=>s+vault[6*j+i]*value,0));
  }

  horizonAdjust(pos,v){
    this.choose(pos,v);
    return this.u[0]*.045;
  }

  // At sparse initial detections estimate rail velocity from preceding
  // optical edges. Keep the original landing verification independent.
  motion(dt){
    if(dt===0&&this.start===null&&this.track.length>0&&this.track.length<3&&this.early.length>1){
      const [k,x]=this.early.at(-1),[j,y]=this.early[0];
      if(this.tick-k<=9&&k>j){
        const [t,c]=this.track.at(-1);
        return c+Math.max(-.85,Math.min(.85,(x-y)/(.02*(k-j))))*.02*(this.tick-t);
      }
    }
    return super.motion(dt);
  }

  observe(view,pos,v,yaw,up){
    const active=this.start!==null;
    if(active&&this.phase>=41&&view&&view.distance>1.62&&view.distance<2.80&&
      view.landing==='clear'&&view.height>=.025&&view.height<=.135&&view.depth<=.19&&
      up>=.997&&Math.abs(yaw)<=.045){
      const x=pos+Math.cos(yaw)*view.distance;
      if(this.preview.length){
        const [k,last]=this.preview.at(-1),dt=(this.tick-k)*.02;
        let expected=last;
        if(this.preview.length>=2){
          const [t,y]=this.preview.at(-2);
          expected+=dt*Math.max(-.85,Math.min(.85,(last-y)/(.02*(k-t))));
        }
        if(dt>.18||Math.abs(x-expected)>.04)this.preview=[];
      }
      this.preview.push([this.tick,x,view.height,view.depth]);
      if(this.preview.length>4)this.preview.shift();
    }
    // Seed the next track after recovery. Keel still verifies the landing
    // at close range and enforces speed, tilt, heading and depth checks.
    if(!active&&this.preview.length){
      if(!this.track.length&&this.tick-this.preview.at(-1)[0]<=6){
        this.track=this.preview.map(row=>row.slice(0,2));
        this.seen=this.preview.map(row=>row.slice(2));
        [this.centre,this.velocity,this.acc]=fit(this.track);
        this.early=[];
      }
      this.preview=[];
    }
    super.observe(view,pos,v,yaw,up);
    if(this.reason)return;
    if(!active&&view&&view.distance>1&&view.distance<3.55&&view.height>=.025&&view.height<=.135){
      const x=view.front*Math.cos(yaw)+pos,last=this.early.at(-1);
      if(last&&(this.tick-last[0]>9||Math.abs(last[1]-x)>.17))this.early=[];
      this.early.push([this.tick,x]);
      if(this.early.length>4)this.early.shift();
    }
    if(this.start===null){this.gaps=null;return}
    this.choose(pos,v);
    const f=this.phase,u=this.u;
    this.preload=this.compression+u[1]*10;
    const b=f>=21?clip((f-21)/5):0,c=Math.min(1,Math.max(0,(f-31)/3));
    for(let j=0;j<2;j++){
      const timing=(1-b)*.51*u[2+j]+b*((1-c)*1.75*u[6+j]+c*1.25*u[8+j]);
      this.net.axis[24*j]=this.base[24*j]+timing;
    }
  }

  update(...inputs){
    const cmd=super.update(...inputs);
    if(this.veto||this.phase<18||this.phase>=40)return cmd;
    for(let j=0;j<2;j++){
      const f=this.axles[j];
      const tuck=Math.max(0,Math.min(1,(f-18)/4,(35-f)/3));
      const settle=Math.max(0,Math.min(1,(f-32)/3,(40-f)/3));
      const swing=.145*tuck*this.u[4+j],knee=.065*settle*this.u[10+j];
      cmd.delta[3*j]+=swing;
      cmd.delta[3*j+1]+=knee;
      for(const leg of [2*j,2*j+1]){
        cmd.legs[3*leg+1]+=swing;
        cmd.legs[3*leg+2]+=knee;
      }
    }
    return cmd;
  }
}
