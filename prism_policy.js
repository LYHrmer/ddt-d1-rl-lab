// Evaluate the same candidate set at loading and after eight sensor ticks.
// The second decision commits. Axle control continues to run at 50 Hz.
import {Vault} from './vault_policy.js?v=577902dcb979';
import {features} from './vault_gap.js?v=577902dcb979';
import {evaluate,validate} from './prism_value.js?v=577902dcb979';

// The builder inserts the exact Python action table before bundling.
export const options=[[0,0,0,0,0,0,0,0,0,0,0],[-2,0,0,0,0,0,0,0,0,0,-8],[-1,1,1,0,0,0,-0.4,0,0.3,0.3,-8],[-1,-1,1,0,0,-0.2,0,-0.4,0.3,0.3,-8],[0,0,0,0,0,0,0,0,0,0,-10],[0,0,0,0,0,-0.3,0,-0.4,0.7,0.6,-8],[1,0,0,1,0,-0.25,0,-0.7,0.4,0.3,-8],[2,0,0,0,0,0,0,0,0,0,-8],[2,1,1,1,0,0.12,-0.3,0,0.3,0.3,-6],[3,-1,1,1,0,0.2,0,-0.5,0.4,0.3,-8]];

export class Prism extends Vault {
  constructor(net){
    super(net);
    validate(net.prism,options.length);
    this.model=net.prism;
    this.events=[];
    this.edges=[];
    this.pick=0;
    this.neutral=this.compression;
  }

  observe(view,pos,v,yaw,up){
    if(view&&view.front>.63&&view.front<3.55&&view.height>=.025&&view.height<=.135){
      const x=pos+view.front*Math.cos(yaw),last=this.edges.at(-1);
      if(last&&(this.tick-last[0]>12||Math.abs(x-last[1])>.19))this.edges=[];
      this.edges.push([this.tick,x]);
      if(this.edges.length>20)this.edges.shift();
    }
    super.observe(view,pos,v,yaw,up);
  }

  horizonAdjust(pos,v){
    const delta=super.horizonAdjust(pos,v);
    this.triggerDistance=this.motion(0)-pos;
    return delta;
  }

  inputs(pos,v){
    const z=features(this,pos,v),event=this.events.at(-1),goal=this.net.goal;
    const elapsed=(this.tick-this.start)*.02;
    z.push(this.phase*.14,(event.dist-.6*goal)*5,(event.plan-.60*goal)*6,
      (pos-this.origin-elapsed*goal)*20,this.memory[3],...this.proprio);
    const hist=this.edges.length?this.edges:this.track,[k,x]=hist.at(-1);
    const slopes=[6,12,21,30,42,54].map(lag=>{
      const error=row=>Math.abs(row[0]-k+lag);
      const [j,y]=hist.reduce((a,b)=>error(b)<error(a)?b:a);
      return Math.max(-1,Math.min(1,(x-y)/(.02*Math.max(1,k-j))));
    });
    z.push(Math.min(1,(this.tick-k)*.1),(k-hist[0][0])/54,...slopes,
      (slopes[0]-slopes[2])*3,(slopes[1]-slopes[4])*3,(slopes[0]-2*slopes[2]+slopes[4])*5);
    return z;
  }

  choose(pos,v){
    super.choose(pos,v);
    if(this.start===null)return;
    const age=this.tick-this.start;
    if(!age){
      this.pick=0;
      this.events.push({start:this.tick,dist:this.triggerDistance,plan:this.motion(.56)-pos});
    }
    if(!age||age===8){
      const x=this.inputs(pos,v);
      const dec=evaluate(this.model,x,options.length);
      this.events.at(-1)[age?'decision':'early']=dec;
      if(age)this.pick=dec.index;
    }
    const z=options[this.pick];
    this.compression=this.neutral+z[0]/.22;
    for(let j=2;j<8;j++)this.u[j]+=z[j];
    this.u[10]+=z[8];this.u[11]+=z[9];
  }

  get choice(){
    if(this.start===null)return null;
    const event=this.events.at(-1);
    return event?.decision??event?.early??null;
  }

  update(...inputs){
    const [,,,rot,gyro,q,rate]=inputs;
    this.proprio=[-rot[6]*20,gyro[1]*.5,(q[2]-q[10])*12,(rate[2]+rate[10])*.25,
      (rate[3]+rate[11]-27.58*this.net.goal)*.25];
    const cmd=super.update(...inputs),f=this.phase;
    if(this.veto||f<0||!this.pick)return cmd;
    const z=options[this.pick],drive=z[1],trim=z[10];
    if(drive<0&&f>=17.6&&f<19){
      cmd.legs[2]-=.36;
      cmd.legs[5]-=.36;
    }
    if(drive>0&&f>=8&&f<15)for(let j=0;j<4;j++){
      cmd.legs[3*j+2]+=f<13?-.035:.08*drive;
      cmd.legs[3*j+1]+=f<13?.016:-.017*drive;
    }
    if(f>=19&&f<32&&trim){
      cmd.delta[2]+=trim;
      cmd.delta[5]+=trim;
      this.rates=[cmd.delta[2],cmd.delta[5]];
    }
    return cmd;
  }
}
