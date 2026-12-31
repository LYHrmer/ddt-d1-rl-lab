// Axis sensor controller. Same FIFO and encoder servo in axis_io.js.
import {Flux} from './flux_policy.js?v=03d0d88caf6f';

const clip=(x,b=1)=>Math.max(-b,Math.min(b,x));

export class Axis extends Flux {
  constructor(net){
    super(net);
    if(net.axis.length!==48||!net.axis.every(Number.isFinite))throw Error('Invalid Axis weights');
    this.axles=[-1,-1];
    this.offsets=[0,0];
    this.braking=0;
  }
  brake(v,r){
    if(!this.braking)this.stopSpeed=Math.max(0,v);
    this.braking++;
    this.veto=true;
    this.stage='brake';
    this.stopSpeed=Math.max(0,Math.min(this.stopSpeed,v+.09)-.20);
    const u=Math.max(0,13.79*this.stopSpeed+clip(5*(this.stopSpeed-v),1.5));
    this.rates=[u,u];
    return {delta:[0,0,u,0,0,u],legs:Array(4).fill([0,clip(r[6],.14),0]).flat(),steer:0};
  }
  update(view,pos,v,r,gyro,q,rate,y,vy){
    if(this.reason){this.tick++;return this.brake(v,r)}
    const cmd=super.update(view,pos,v,r,gyro,q,rate,y,vy);
    if(this.veto)return this.brake(v,r);
    const f=this.phase;
    this.axles.fill(f);
    if(f<17||f>=41){this.offsets.fill(0);return cmd}
    const {motor,edges,axis,goal,scale}=this.net;
    const z=[1,clip(this.velocity*3),clip(this.shift*9),clip((goal-2.1)*5),
      clip(-r[6]*13),clip(gyro[1]*.43),clip(this.memory[2]*2),this.relief];
    const signal=j=>Math.tanh(z.reduce((a,b,i)=>a+b*axis[8*j+i],0));
    const index=x=>edges.filter(e=>e<=x+.38).length-1;
    const i=index(f),factor=f<22?.82:Math.min(3,(f-21)*.72,(41-f)*.7);
    for(const k of [0,1]){
      const j=3*k,off=.48*this.offsets[k]+.52*factor*signal(j);
      this.offsets[k]=off;
      this.axles[k]+=off;
      const sign=off>=0?1:-1,dist=Math.abs(off),n=Math.floor(dist);
      const m=index(f+sign*n),h=index(f+sign*(n+1)),amp=f<21?.35:1;
      for(let c=0;c<3;c++){
        const ref=idx=>motor[3+6*idx+j+c];
        let d=(ref(m)+(dist-n)*(ref(h)-ref(m))-ref(i))*scale[j+c];
        if(c===0)d+=.058*amp*signal(j+2);
        if(c===1)d+=.084*amp*signal(j+1);
        cmd.delta[j+c]+=d;
        if(c<2)for(const leg of [2*k,2*k+1])cmd.legs[3*leg+c+1]+=d;
      }
    }
    this.rates=[cmd.delta[2],cmd.delta[5]];
    return cmd;
  }
}
