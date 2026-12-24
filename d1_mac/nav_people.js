// Match nav_people.py. The planner receives the pillar only, never walker state.
export const peopleModes=['walk','group','blind','social','rush','dense','peak','rear'];
const dt=.002;
class Person {
  constructor(x,y,speed,delay,goals,reaction=''){
    const heading=goals.length?Math.atan2(goals[0][1]-y,goals[0][0]-x):Math.atan2(-y,-1);
    Object.assign(this,{x,y,speed,delay,goals,reaction,heading,vx:0,vy:0,
      bend:0,sidestep:0,yielding:false,pace:1});
  }
  respond(q,v,ux,uy){
    const x=this.x-q[0],y=this.y-q[1],a=ux*this.speed-v[0],b=uy*this.speed-v[1];
    const tau=Math.min(1.85,Math.max(0,-(x*a+y*b)/Math.max(.01,a*a+b*b)));
    const conflict=Math.hypot(x+a*tau,y+b*tau)<1.32;
    if(this.reaction==='pass'){
      if(!this.bend&&conflict&&x>0)this.bend=y+b*tau>=0?1.55:-1.55;
      if(x<-.65)this.bend=0;
      this.yielding=!!this.bend;
    }else this.yielding=this.goals.length===3&&Math.abs(this.y)>.78&&Math.abs(this.y)<1.10&&conflict&&x>-.45;
  }
  advance(tick,q,v){
    this.vx=this.vy=0;
    if(!this.goals.length||tick*dt<=this.delay){
      this.yielding=false;
      return;
    }
    const [gx,gy,dwell]=this.goals[0],dx=gx-this.x,dy=gy-this.y+this.sidestep;
    const distance=Math.hypot(dx,dy),ux=dx/distance,uy=dy/distance;
    if(this.reaction&&tick%10===1)this.respond(q,v,ux,uy);
    let step=0;
    if(this.reaction==='pass'){
      step=Math.max(-1.08,Math.min(1.08,2.4*(this.bend-this.sidestep)));
      this.sidestep+=step*dt;
    }
    if(this.reaction==='wait')this.pace=this.yielding?Math.max(0,this.pace-4*dt):Math.min(1,this.pace+2.5*dt);
    const speed=Math.min(this.speed*this.pace,distance/dt);
    this.vx=ux*speed;
    this.vy=uy*speed+step;
    if(speed||step)this.heading=Math.atan2(this.vy,this.vx);
    this.x+=this.vx*dt;
    this.y+=this.vy*dt;
    if(distance<=this.speed*this.pace*dt+1e-12){
      this.goals.shift();
      this.delay=tick*dt+dwell;
    }
  }
  snapshot(){
    const {x,y,vx,vy,heading,reaction,yielding}=this;
    return {kind:'person',x,y,z:.85,hx:.22,hy:.22,hz:.85,vx,vy,heading,interactive:!!reaction,yielding};
  }
}

export function generatePeople(mode,seed,react=true){
  let state=Math.imul(seed+1,2654435761)>>>0;
  const sample=(lo,hi)=>{
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    return lo+(hi-lo)*(state/4294967296);
  };
  const side=sample(0,1)>.5?1:-1,people=[],boxes=[];
  const crossing=(x,y,speed,delay)=>people.push(new Person(x,y,speed,delay,[[x,y>0?-2.7:2.7,0]]));
  if(mode==='walk'){
    crossing(sample(2,2.4),side*sample(2.35,2.85),sample(.68,1.28),sample(0,.6));
    crossing(sample(3.36,3.8),-side*sample(2.35,2.85),sample(.68,1.28),sample(1.45,2.2));
  }
  const rush=mode==='rush';
  if(mode==='blind'||rush||mode==='peak'||mode==='rear')
    boxes.push({kind:'pillar',x:1.85,y:side*1.17,z:1.4,hx:.42,hy:.42,hz:1.4});
  if(mode==='blind'||rush){
    crossing(sample(2.62,2.75),side*2.65,sample(1.05,1.45),sample(.9,1.6));
  }
  if(mode==='group'||rush){
    const center=rush?sample(3.5,3.53):sample(2.63,2.79),s=rush?-side:side;
    const speed=sample(.68,1.03),delay=rush?sample(1.65,2.25):sample(0,.65);
    const dwell=rush?sample(.6,1.5):sample(1.1,2.2);
    for(const [dx,dy] of [[-.26,0],[.26,0],[0,.58]]){
      const x=center+dx;
      people.push(new Person(x,s*(2.24+dy),speed,delay,[[x,s*(dy-.18),dwell],[x,s*(dy-2.74),0]]));
    }
    if(rush)people.push(new Person(2.55,-side*2,sample(.84,1.12),sample(.14,.54),
      [[1.62,0,0],[.62,side*.5,0],[.2,side*2.25,0]],react?'wait':''));
    else people.push(new Person(sample(3.69,3.8),side*sample(.4,.6),0,0,[]));
  }
  if(mode==='social'){
    const y=sample(-.22,.22);
    people.push(new Person(4.6,y,sample(.65,.95),0,[[-2.8,y,0]],react?'pass':''));
    crossing(sample(3.54,3.78),side*2.65,sample(.76,1.15),sample(2.52,2.97));
  }
  function file(x,s,n,lead,speed,delay,dwell){
    for(let i=0;i<n;i++){
      const offset=i*.56;
      people.push(new Person(x,s*(lead+offset),speed,delay,
        [[x,s*(offset-.24),dwell],[x,s*(offset-2.86),0]]));
    }
  }
  if(mode==='dense'){
    for(let k=0;k<2;k++){
      const s=k?-side:side,delay=k?sample(2.45,3.4):sample(0,.42);
      for(let lane=0;lane<2;lane++){
        const x=(k?3.1:1.78)+.59*lane+sample(-.04,.04);
        file(x,s,2,sample(1.65,1.96),sample(1,1.36),delay+sample(0,.18),sample(.08,.45));
      }
    }
  }
  if(mode==='peak'||mode==='rear'){
    file(sample(2.65,2.70),side,3,sample(1.42,1.72),sample(1.06,1.32),
      sample(.55,1),sample(.08,.3));
    file(sample(3.20,3.25),-side,4,sample(1.05,1.22),sample(.95,1.23),
      sample(1.55,2.2),sample(.24,.6));
    file(sample(3.74,3.79),side,4,sample(1.05,1.22),sample(1,1.3),
      sample(3.2,4),sample(.12,.4));
    people.push(new Person(2.15,-side*2,sample(.84,1.12),sample(.14,.54),
      [[1.62,0,0],[.62,side*.5,0],[.2,side*2.25,0]],react?'wait':''));
    if(mode==='rear'){
      const x=sample(-1.40,-1.25),speed=sample(.84,1.20),middle=sample(3.4,4.3);
      crossing(x,sample(0,1)>.5?2.62:-2.62,speed,middle-2.62/speed);
    }
  }
  return {mode,people,boxes};
}
