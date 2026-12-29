// Sensor-only browser controller. Mirror flux_policy.py at 50 Hz.
const clip=(v,b=1)=>Math.max(-b,Math.min(b,v));
const dot=(w,x,i=0)=>x.reduce((a,v,j)=>a+v*w[j+i],0);
function median(a){
  a.sort((a,b)=>a-b);
  return (a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2;
}

// Fit position, speed and acceleration from depth history, using seconds.
function estimate(track){
  const [t,x]=track.at(-1),n=track.length;
  if(n<3)return [x,0,0];
  let st=0,su=0,sv=0,sw=0,sx=0,sy=0,sz=0;
  for(const [tick,z] of track){
    const a=.02*(tick-t),b=a*a,dx=z-x;
    st+=a;su+=b;sv+=a*b;sw+=b*b;
    sx+=dx;sy+=dx*a;sz+=dx*b;
  }
  const A=su-st*st/n+.0007,B=sv-st*su/n,C=sw-su*su/n+.00026;
  const D=sy-st*sx/n,E=sz-su*sx/n;
  const v=clip((D*C-E*B)/(A*C-B*B),.61),acc=clip(2*(A*E-D*B)/(A*C-B*B),1.2);
  return [x+clip((sx-st*v-.5*su*acc)/n,.008),v,acc];
}

export class Flux {
  constructor(net){
    this.net=net;
    this.tick=0;
    this.actions=[];
    if(![48,80].includes(net.flow.length))throw new Error('Invalid Flux parameter count');
    this.memory=[0,0,0,0];
    this.support=[0,0,0,0];
    this.updates=0;
    this.rates=[0,0];
    this.com=[0,0,0];
    this.stage='cruise';
    this.reset();
  }
  reset(){
    this.start=this.reason=null;
    this.phase=-1;
    this.seen=[];
    this.track=[];
    this.velocity=this.acc=this.shift=0;
    this.verified=this.veto=false;
  }
  motion(dt){
    const t=dt+.02*(this.tick-this.track.at(-1)[0]),g=this.net.flow;
    return this.centre+clip(this.velocity*t*(.80+.07*g[0])+this.acc*t*t*(.35+.08*g[1]),.32);
  }
  observe(view,pos,v,yaw,up){
    const active=this.start!==null;
    if(active&&this.phase>=15)return;
    if(view&&view.distance>(active?.65:.96)&&view.distance<(active?1.7:2.8)){
      const x=view.distance*Math.cos(yaw)+pos;
      if(view.landing!=='clear'||view.height<.025||view.height>.135||view.depth>.19){
        if(!active&&view.distance<1.7)this.reason='landing';
      }else if(this.track.length&&Math.abs(this.track.at(-1)[1]-x)>.04){
        if(!active)this.reason='inconsistent';
      }else{
        this.track.push([this.tick,x]);
        if(this.track.length>12)this.track.shift();
        [this.centre,this.velocity,this.acc]=estimate(this.track);
        if(active)this.updates++;
        else{
          this.seen.push([view.height,view.depth]);
          if(this.seen.length>5)this.seen.shift();
          if(this.seen.length>=3){
            const [h,d]=[0,1].map(i=>median(this.seen.map(z=>z[i])));
            this.relief=clip((h-.095)*20+(d-.05)*4);
            if(view.distance<=1.62&&Math.abs(h-view.height)<.015&&Math.abs(d-view.depth)<.035)this.verified=true;
          }
        }
      }
    }
    if(active||this.seen.length<5||this.reason)return;
    const {motor:w,flow:g,goal}=this.net;
    const horizon=.57+.045*w[0]+.05*w[1]*(v-2.1)+.018*w[2]*this.relief;
    const trigger=Math.max(1.08,v*horizon+.008*g[2]),dx=this.motion(0)-pos;
    if(dx<=trigger){
      if(!this.verified)this.reason='unverified';
      else if(dx<trigger-.047)this.reason='late';
      else if(Math.abs(v-goal)>.105)this.reason='speed';
      else if(up<.997)this.reason='tilt';
      else if(Math.abs(yaw)>.045)this.reason='heading';
      else{
        this.start=this.tick;
        this.phase=this.shift=this.updates=0;
        this.origin=pos;
        this.actions.push('jump');
      }
    }
  }
  advancePhase(pos,v,q,rate,pitch,gyro){
    const {flow:g,goal}=this.net,f=this.phase,elapsed=(this.tick-this.start)*.02;
    this.shift=this.motion(Math.max(0,.56-elapsed))-this.origin-(.60*goal-.016);
    const knee=(q[2]+q[6]+q[10]+q[14])*.25,flex=(rate[2]+rate[6]+rate[10]+rate[14])*.25;
    const [,,m2,m3]=this.memory;
    if(f<13){
      const ahead=clip(this.shift/Math.max(.032,.02*(goal-this.velocity)),5);
      const lead=ahead*(.86+.09*g[3])+.22*g[4]+.25*g[5]*this.relief+.20*g[6]*m2;
      const step=clip((13-f)/Math.max(.6,14+lead-elapsed*50),1.48);
      this.phase=Math.min(13,f+Math.max(.48,step));
      if(this.phase>12.57)this.phase=13;
    }else if(f<19){
      const drive=(knee+1.60)*2.5+flex*.075+pitch*4;
      this.phase=Math.min(19,f+1+.13*Math.tanh(.42*drive+.23*g[7]+.3*g[8]*drive+.25*g[9]*m2));
      if(this.phase>18.55)this.phase=19;
    }else if(f<22){
      this.phase=Math.min(22,f+1+.09*Math.tanh(.2*flex+.2*g[10]*m2+.2*g[11]));
      if(this.phase>21.6)this.phase=22;
    }else if(f<31){
      const z=clip((this.motion(.04)-pos-(31-f)*.046+.06)*7);
      const inc=Math.tanh(-.52*z+.3*g[12]*z+.23*g[13]+.24*g[14]*m2+
                          .25*g[15]*pitch*12+.2*g[16]*this.relief+.24*g[17]*this.velocity*3);
      this.phase=Math.min(31,f+1+.32*inc);
      if(this.phase>30.55)this.phase=31;
    }else if(f<35){
      const inc=Math.tanh(.35*gyro[1]+.22*g[18]+.27*g[19]*m2+.26*g[20]*m3);
      this.phase=Math.min(35,f+1+.24*inc);
      if(this.phase>34.54)this.phase=35;
    }else{
      const err=Math.abs(pitch)*16+Math.abs(gyro[1])*.38+Math.abs(knee+1.54)*5+Math.abs(flex)*.21;
      const inc=Math.tanh(.4-.56*err+.34*g[21]+.24*g[22]*m3+.24*g[23]*m2);
      this.phase=f+1+.38*inc;
      return this.phase>=41&&err+.24*Math.abs(m3)+Math.abs(v-goal)*1.2<.46+.14*Math.tanh(g[24]);
    }
    return false;
  }
  update(view,pos,v,r,gyro,q,rate,y,vy){
    const {motor:w,balance,fk,edges,scale,goal,flow:g}=this.net;
    ++this.tick;
    const yaw=Math.atan2(r[3],r[0]),roll=Math.atan2(r[7],r[8]),pitch=Math.asin(clip(-r[6]));
    this.memory=[yaw*24,gyro[2]*3,pitch*12,gyro[1]*.4].map((x,j)=>{
      const decay=.76+.14*Math.tanh(g[25+j]);
      return decay*this.memory[j]+(1-decay)*clip(x,1.5);
    });
    this.observe(view,pos,v,yaw,r[8]);
    if(this.reason){
      this.veto=true;
      this.rates=[0,0];
      return {base:0,delta:Array(6).fill(0),legs:Array(12).fill(0),steer:0};
    }
    if(this.start!==null&&this.tick>this.start&&this.advancePhase(pos,v,q,rate,pitch,gyro))this.reset();
    const f=this.phase;
    this.stage=f<0?'cruise':f<13?'load':f<19?'push':f<31?'tuck':f<35?'extend':'recover';
    const rel=fk.map(a=>a[0]+dot(a,q,1)),com=[0,3,6].map(i=>dot(r,rel,i));
    this.com=com;
    const [m0,m1,m2,m3]=this.memory;
    let legs=Array(12).fill(0),delta;
    if(f<0){
      const aim=Math.min(goal,this.tick*.060),u=13.79*aim+.4+clip((aim-v)*6,2);
      delta=[0,0,u,0,0,u];
    }else{
      const bend=(q[2]+q[6]-q[10]-q[14])*.5,spin=(rate[3]+rate[7]-rate[11]-rate[15])*.5;
      const z=[pitch*12,gyro[1]*.32,(goal-v)*4,bend*6,spin*.12,this.relief,(goal-2.1)*4,
        roll*16,gyro[0]*.4,com[0]*12,com[1]*15].map(x=>clip(x,1.5));
      const i=edges.filter(t=>t<=f+.38).length-1;
      delta=scale.map((s,j)=>s*(w[3+6*i+j]+z.reduce((v,x,k)=>v+x*w[3+6*(edges.length+k)+j],0)));
      for(const j of [2,5])delta[j]+=13.79*goal+.4;
      const residual=Math.tanh(g[29]*m2+g[30]*m3+g[31]*this.velocity*3+g[32]*clip(this.shift*8));
      delta[1]+=.026*residual;delta[4]-=.026*residual;
      delta[2]+=.62*residual;delta[5]-=.62*residual;
      if(f>=21&&f<35){
        delta[4]+=.022*(g[33]+g[34]*this.relief);
        delta[3]+=.022*(g[35]+g[36]*this.velocity*3);
      }
      const hip=w.at(-4)*z[7]*.028+w.at(-3)*z[8]*.022,lateral=w.at(-2)*z[7]*.042+w.at(-1)*z[8]*.031;
      legs=[0,3].flatMap(j=>[-1,1].flatMap(sign=>[hip,delta[j],delta[j+1]+sign*lateral]));
    }
    const feat=[y*8,vy*7,r[3]*25,gyro[2]*4,r[7]*15,com[1]*20].map(x=>clip(x,1.5));
    let [ds,hip,lean]=[0,6,12].map(i=>Math.tanh(dot(balance,feat,i+(f>=0?18:0))));
    hip+=.4*Math.tanh(g[37]*m0+g[38]*m1+g[39]*feat[4]);
    lean+=.45*Math.tanh(g[40]*m0+g[41]*m1+g[42]*feat[4]);
    for(let k=0;k<4;k++){
      legs[k*3]+=.04*hip;
      legs[k*3+2]+=.045*lean*(k%2?1:-1);
    }
    const corr=Math.tanh((g[43]*.5-.6)*m0+g[44]*.5*m1+g[45]*.6*feat[1]+(g[46]*.6-.48)*feat[2]+g[47]*.4*feat[3]);
    let steer=clip(clip(-12*yaw-1.4*gyro[2],2)+3.4*ds+1.6*corr,4);
    if(g.length===80){
      // Infer asymmetric support using joint and inertial history only.
      this.support=[gyro[0]*1.4,roll*18,(q[2]-q[6])*12,(q[10]-q[14])*12].map((x,j)=>{
        const decay=.66+.25*Math.tanh(g[48+j]);
        return decay*this.support[j]+(1-decay)*clip(x,1.5);
      });
      const state=[...this.support,...feat.slice(1,4)];
      const [dh,dl,dr,turn]=[52,59,66,73].map(i=>Math.tanh(dot(g,state,i)));
      for(let k=0;k<4;k++){
        legs[k*3]+=.038*dh;
        legs[k*3+2]+=.067*(k<2?dl:dr)*(k%2?1:-1);
      }
      steer=clip(steer+2.2*turn,4);
    }
    this.rates=[delta[2],delta[5]];
    return {legs,delta,steer};
  }
}
