// 50 Hz D1 actor. Sensor packets only, identical state order to pulse_policy.py.
const clamp=(v,m)=>Math.max(-m,Math.min(m,v));
const median=a=>{a.sort((a,b)=>a-b);return (a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2};
const dot=(w,x,i=0)=>x.reduce((a,v,j)=>a+v*w[j+i],0);

export class Pulse {
  constructor(net){
    this.net=net;
    this.tick=0;
    this.actions=[];
    this.reset();
  }
  reset(){
    this.start=null;
    this.seen=[];
    this.verified=this.veto=false;
  }
  update(view,pos,v,r,gyro,q,rate,y,vy){
    const {motor:w,balance,fk,edges,scale,goal}=this.net;
    ++this.tick;
    const yaw=Math.atan2(r[3],r[0]),roll=Math.atan2(r[7],r[8]),pitch=Math.asin(clamp(-r[6],1));
    this.phase=-1;
    if(this.start===null&&view&&view.distance>.96&&view.distance<2.8){
      const x=view.distance*Math.cos(yaw)+pos;
      if(view.landing!=='clear'||view.height<.025||view.height>.135||view.depth>.19){
        if(view.distance<1.7)this.veto=true;
      }else{
        if(this.seen.length&&Math.abs(this.seen.at(-1)[0]-x)>.04)this.veto=true;
        this.seen.push([x,view.height,view.depth]);
        if(this.seen.length>5)this.seen.shift();
        if(this.seen.length>=3){
          const [centre,h,d]=[0,1,2].map(i=>median(this.seen.map(z=>z[i])));
          this.centre=centre;
          this.relief=clamp((h-.095)*20+(d-.05)*4,1);
          if(view.distance<=1.62&&Math.abs(h-view.height)<.015&&Math.abs(d-view.depth)<.035)this.verified=true;
        }
      }
    }
    if(this.start===null&&this.seen.length>=5){
      const dx=this.centre-pos,trigger=Math.max(1.08,v*(.57+.045*w[0]+.05*w[1]*(v-2.1)+.018*w[2]*this.relief));
      if(dx<=trigger){
        if(!this.verified||dx<trigger-.047||Math.abs(v-goal)>.105||r[8]<.997||Math.abs(yaw)>.045)this.veto=true;
        else{this.start=this.tick;this.actions.push('jump')}
      }
    }
    if(this.start!==null){
      this.phase=this.tick-this.start;
      if(this.phase>=50){this.reset();this.phase=-1}
    }
    if(this.veto)return {base:0};
    const rel=fk.map(a=>a[0]+dot(a,q,1));
    const com=[0,3,6].map(i=>dot(r,rel,i));
    this.com=com;
    const f=this.phase;
    let legs=Array(12).fill(0),delta;
    if(f<0){
      const aim=Math.min(goal,this.tick*.060),u=13.79*aim+.4+clamp((aim-v)*6,2);
      delta=[0,0,u,0,0,u];
    }else{
      const bend=(q[2]+q[6]-q[10]-q[14])*.5,spin=(rate[3]+rate[7]-rate[11]-rate[15])*.5;
      const z=[pitch*12,gyro[1]*.32,(goal-v)*4,bend*6,spin*.12,this.relief,(goal-2.1)*4,
        roll*16,gyro[0]*.4,com[0]*12,com[1]*15].map(x=>clamp(x,1.5));
      const i=edges.filter(t=>t<=f).length-1;
      delta=scale.map((s,j)=>s*(w[3+6*i+j]+z.reduce((v,x,k)=>v+x*w[3+6*(edges.length+k)+j],0)));
      for(const j of [2,5])delta[j]+=13.79*goal+.4;
      const hip=w.at(-4)*z[7]*.028+w.at(-3)*z[8]*.022,lateral=w.at(-2)*z[7]*.042+w.at(-1)*z[8]*.031;
      legs=[0,3].flatMap(j=>[-1,1].flatMap(sign=>[hip,delta[j],delta[j+1]+sign*lateral]));
    }
    const features=[y*8,vy*7,r[3]*25,gyro[2]*4,r[7]*15,com[1]*20].map(x=>clamp(x,1.5));
    const [ds,hip,lean]=[0,6,12].map(i=>Math.tanh(dot(balance,features,i+(f>=0?18:0))));
    for(let k=0;k<4;k++){
      legs[k*3]+=.04*hip;
      legs[k*3+2]+=.045*lean*(k%2?1:-1);
    }
    const steer=clamp(clamp(-12*yaw-1.4*gyro[2],2)+3.4*ds,4);
    this.rates=[delta[2],delta[5]];
    return {legs,delta,steer};
  }
}
