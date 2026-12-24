// Browser translation of quad_policy.py. The cloud is already levelled in the
// current heading frame. Positive y is left. No course geometry enters here.
export const clip=(n,r)=>Math.max(-r,Math.min(r,n));
export const DX=.04,axle=[.176,.176,-.201,-.201];
export const median=a=>{
  a.sort((v,w)=>v-w);
  const m=a.length>>1;
  return a.length%2?a[m]:(a[m-1]+a[m])/2;
};

class Tracks {
  constructor(){
    this.z=[new Map(),new Map()];
    this.travel=this.v=this.age=0;
  }
  update(depth,speed){
    this.travel+=.01*(speed+this.v);
    this.v=speed;
    this.age++;
    if(this.age>16)for(const row of this.z)row.clear();
    if(!depth)return;
    const bins=new Map(),heights=[];
    for(const [x,y,h] of depth){
      if(x<.70||x>=1.62||Math.abs(Math.abs(y)-.22)>=.07||h<=-.95||h>=-.08)continue;
      const key=Math.floor((x+this.travel)/DX+.5)*2+Number(y<0);
      const bin=bins.get(key)??{n:0,high:-Infinity};
      bin.n++;bin.high=Math.max(bin.high,h);
      bins.set(key,bin);heights.push(h);
    }
    if(heights.length<20)return;
    this.age=0;
    const points=[],overlap=[];
    for(const [key,{n,high}] of bins){
      if(n<2)continue;
      const row=this.z[key&1],index=Math.floor(key/2);
      points.push([row,index,high]);
      if(row.has(index))overlap.push(row.get(index)-high);
    }
    const shift=overlap.length>=6?median(overlap):-median(heights);
    for(const row of this.z)for(const i of row.keys())if(i*DX<this.travel-.65)row.delete(i);
    for(const [row,i,z] of points){
      const value=clip(z+shift,.105);
      row.set(i,row.has(i) ? .3*row.get(i)+.7*value : value);
    }
  }
  sample(side,x){
    const i=Math.floor((this.travel+x)/DX+.5),row=this.z[side];
    return row.get(i)??row.get(i-1)??row.get(i+1)??0;
  }
}

export class Quad {
  constructor(policy){
    if(policy?.version!=='D1-quad-v1')throw Error('Missing D1 four-leg policy');
    this.w=policy.parameters;
    this.reset();
  }
  reset(){
    this.map=new Tracks();
    this.force=Array(4).fill(0);
    this.hubs=Array(4).fill(0);
    this.correction=[0,0];
    this.flex=Array(4).fill(0);
    this.height=Array(4).fill(0);
    this.valid=Array(4).fill(false);
    this.heading=null;
    this.offset=0;
  }
  sense(){}
  surface(rear,side,x,lead){
    const m=this.map;
    const high=Math.max(m.sample(side,x),m.sample(side,x+lead*.5),
                        m.sample(side,x+lead),m.sample(side,x-.045));
    return [high,m.sample(side,x-.09)];
  }
  step(depth,rot,gyro,speed,cmd,action,velocity){
    const m=this.map,w=this.w;
    m.update(depth,speed);
    this.sense();
    const yaw=Math.atan2(rot[3],rot[0]),roll=Math.atan2(rot[7],rot[8]);
    this.heading??=yaw;
    const angle=yaw-this.heading,error=Math.atan2(Math.sin(angle),Math.cos(angle));
    const vy=velocity[1]*Math.cos(this.heading)-velocity[0]*Math.sin(this.heading);
    this.offset+=vy*.02;
    const tilt=clip(w.roll*roll+w.roll_rate*gyro[0],.085);
    const legs=Array(12).fill(0);
    let effort=0;
    for(let i=0;i<4;i++){
      const side=i%2,front=i<2,x=axle[i];
      const lead=(front?w.front_lead:w.rear_lead)+.085*(speed-.6);
      let [high,behind]=this.surface(!front,side,x,lead);
      let rise=Math.max(0,high-behind);
      this.valid[i]=m.z[side].has(Math.round((m.travel+x)/DX));
      this.height[i]=high;
      if(Math.abs(high)<.0025)high=0;
      if(rise<.009)rise=0;
      const target=high*(front?w.front_gain:w.rear_gain)*(rise===0?w.bank:1)+
                   (front?w.front_peak:w.rear_peak)*rise+(1-2*side)*tilt;
      this.flex[i]+=clip(clip(target,.4)-this.flex[i],w.slew);
      legs[3*i+1]=clip(this.flex[i]*(front?w.hip_front:w.hip_rear),.25);
      legs[3*i+2]=-this.flex[i];
      effort=Math.max(effort,Math.abs(this.flex[i]));
    }
    const delta=action.delta.slice();
    const push=w.boost*Math.min(1,effort*3)+w.drive*clip(cmd-speed,.5);
    for(const j of [2,5])delta[j]=clip(delta[j]+push,5);
    const adjust=-w.steer*error-w.damping*gyro[2]-w.track*clip(this.offset,.15)-w.lateral*vy;
    return {...action,legs,delta,steer:action.steer+clip(adjust,5)};
  }
}
