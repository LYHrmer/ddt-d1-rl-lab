// Causal 50 Hz force estimator. The adapter below is the only simulator interface.
// D1's MJCF motors use direct, unit transmissions. These effective Nm/A values
// are simulation assumptions, not measurements from D1 motor controllers.
const kt=[.75,.95,.95,.22];
const amperes=(value,k)=>Math.round(100*value/kt[k])*.01;
export function readSensors(sim){
  const d=sim.d;
  return {
    q:d.qpos.slice(7,23),dq:d.qvel.slice(6,22),gyro:d.qvel.slice(3,6),
    acc:d.sensordata.slice(0,3),up:sim.rot.slice(6,9),
    current:Array.from(d.actuator_force.subarray(0,16),(x,i)=>amperes(x,i%4))
  };
}

export function features(s,previous,i){
  const {q,dq,gyro,acc,up,current}=s;
  const k=4*i,left=i%2===0?1:-1;
  const input=[i<2?1:-1,up[0],left*up[1],up[2],acc[0],left*acc[1],acc[2]];
  for(let j=0;j<3;j++){
    const sign=j===1?1:left;
    input.push(sign*gyro[j],sign*(gyro[j]-previous.gyro[j])/.002);
  }
  for(let j=k;j<k+4;j++){
    const sign=j===k?left:1;
    if(j!==k+3)input.push(sign*q[j]);
    input.push(sign*current[j],sign*dq[j],sign*(dq[j]-previous.dq[j])/.002);
  }
  return input;
}

// Wheel-centre FK from the fixed D1 link transforms, three encoder angles
// per leg and the IMU gravity direction. No world position or terrain height.
function rotate([w,x,y,z],[a,b,c]){
  const k=2/(w*w+x*x+y*y+z*z);
  const u=k*(y*c-z*b),v=k*(z*a-x*c),t=k*(x*b-y*a);
  return [a+w*u+y*t-z*v,b+w*v+z*u-x*t,c+w*t+x*v-y*u];
}
export function hub({q,up},i){
  const side=i%2===0?1:-1,k=4*i;
  const a=q[k+1],b=a+q[k+2];
  const quat=side===1?[.500098,-.5001,.499902,-.4999]:[.499898,-.4999,.500102,-.5001];
  const [x,y,z]=rotate(quat,[.25*(Math.cos(a)+Math.cos(b)),.25*(Math.sin(a)+Math.sin(b)),side*.052166]);
  const c=Math.cos(q[k]),s=Math.sin(q[k]),u=x+side*.0905;
  const [dx,dy,dz]=rotate([.499998,.5,.500002,.5],[c*u-s*y,s*u+c*y,z-.0945]);
  return .3593+(dx+(i<2?.282:-.093))*up[0]+(dy+side*.0775)*up[1]+dz*up[2];
}

function mlp({mean,std,layers,scale,shift},features){
  let x=features.map((v,i)=>Math.max(-10,Math.min(10,(v-mean[i])/std[i])));
  for(const {w,b} of layers){
    const y=Array(w.length);
    for(let j=0;j<w.length;j++){
      const row=w[j];
      let v=b[j];
      for(let k=0;k<x.length;k++)v+=row[k]*x[k];
      y[j]=Math.max(0,v);
    }
    x=y;
  }
  return Math.min(800,Math.max(0,100*scale*x[0]**2+shift));
}

export class Sense {
  constructor(weights){
    if(!weights?.layers||!weights.router)throw Error('Missing Sense observer or router');
    this.weights=weights;
    this.counts={roll:0,stairs:0,jump:0,avoid:0,stop:0};
    this.position=[0,0];
    this.force=[0,0,0,0];
    this.height=[0,0,0,0];
  }
  update(packet){
    for(let i=0;i<4;i++){
      this.force[i]=mlp(this.weights,features(packet,this.lag??packet,i));
      this.height[i]=hub(packet,i);
    }
    if(!this.force.every(Number.isFinite))throw Error('Invalid simulated motor packet');
  }
  // Combine perception and candidate motion commands, never the course name
  // or the simulator's obstacle list. Keep PPO logits continuous at the input.
  choose({move,avoid=false,stairs=false,view=null,speed=0}){
    const {ppo,layers}=this.weights.router;
    const linear=(rows,x)=>rows.map(r=>x.reduce((s,v,j)=>s+v*r[j],r.at(-1)));
    let scores=[0,0,0,0];
    if(view){
      const raw=[view.height,view.depth,view.width,view.distance,speed,Number(view.landing==='clear')];
      const input=raw.map((v,i)=>(v-ppo.centre[i])/ppo.scale[i]);
      const logits=linear(ppo.out,linear(ppo.hidden,input).map(Math.tanh));
      const prob=logits.map(z=>Math.exp(2*(z-Math.max(...logits))));
      const sum=prob.reduce((a,b)=>a+b,0);
      scores=prob.map(v=>v/sum);
    }
    const support=this.force.reduce((a,b)=>a+Math.min(1,b/70),0)/4;
    let x=[+!!move,+!!avoid,+!!stairs,+!!view,support,+(view?.landing==='clear'),...scores];
    for(const {w,b} of layers){
      x=w.map((r,i)=>x.reduce((s,v,j)=>s+v*r[j],b[i]));
      if(w.length!==5)x=x.map(v=>Math.max(0,v));
    }
    return ['roll','stairs','jump','avoid','stop'][x.indexOf(Math.max(...x))];
  }
  // The temporal commitment is the duration of a manoeuvre. Release on a
  // stop, steering command, landing veto or completion.
  request(c,v,vy,yaw,speed){
    if(c.phase==='done'||c.phase==='aborted')return null;
    if(!c.skill&&c.ticks>=20&&(!c.view||c.view.clipped||c.view.landing!=='clear'))return 'detour';
    if(v<=0||vy||yaw)return null;
    if(c.skill)return c.skill;
    if(c.ticks<20)return 'scan';
    const option=this.choose({move:true,view:c.view,speed});
    return {roll:'roll',stairs:'step',jump:'jump',avoid:'detour',stop:null}[option];
  }
}
