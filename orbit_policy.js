// Same optical option network as orbit_policy.py. No course metadata.
export function values(obs,net){
  const z=obs.map((v,i)=>Math.max(-5,Math.min(5,(v-net.mean[i])/net.std[i])));
  const q=[0,0,0,0];
  const members=[];
  for(const layers of net.ensemble){
    let h=z;
    for(const [w,b] of layers){
      h=w.map((r,i)=>r.reduce((a,v,j)=>a+v*h[j],b[i]));
      if(w.length!==8)h=h.map(Math.tanh);
    }
    const out=q.map((_,i)=>(h[i+4]+1)/(1+Math.exp(-h[i]))-1);
    members.push(out);
    for(let i=0;i<4;i++)q[i]+=out[i]/net.ensemble.length;
  }
  if(!q.every(Number.isFinite))throw Error('Invalid Orbit state');
  return q.map((v,i)=>v-.5*Math.sqrt(members.reduce((sum,m)=>sum+(m[i]-v)**2,0)/members.length));
}

export class Orbit{
  constructor(net){
    if(net?.version!=='orbit-1'||net.actions.join()!=='roll,step,jump,detour'||net.fields.length!==19)
      throw Error('Invalid Orbit weights');
    this.net=net;
    this.previous=-1;
    this.events=[];
    this.prior=0;
  }
  request(c,v,yawSide,yaw,sim,s){
    if(c.globalRoute&&['','aborted','done'].includes(c.phase))return null;
    if(['aborted','done'].includes(c.phase))return null;
    if(c.skill)return c.skill;
    if(!c.ticks)this.entry=sim.speed;
    if(v<=0||yawSide||yaw)return c.phase==='scan'?'detour':null;
    if(c.ticks<21)return 'scan';
    const t=c.view;
    if(!t||t.clipped){c.abort();return null}
    const [fl,fr,rl,rr]=s.force,f=fl+fr,r=rl+rr,total=f+r;
    const obs=[t.height,t.depth,t.width,t.distance,t.lateral,+(t.landing==='clear'),
       sim.speed,sim.roll,sim.pitch,sim.d.qvel[4],total,(f-r)/(total+50),
       (fl+rl-fr-rr)/(total+50),total-this.prior,this.entry,...[0,1,2,3].map(i=>+(i===this.previous))];
    const scores=values(obs,this.net);
    this.previous=scores.indexOf(Math.max(...scores));
    const action=this.net.actions[this.previous];
    this.events.push({action,obs,scores});
    if(action==='detour'&&!c.globalRoute){
      const sign=t.lateral>=0?-1:1;
      this.bypass={x:c.centre,y:s.position[1]+t.lateral+sign*(t.width/2+.63),d:t.depth};
    }
    return action;
  }
  follow(v,vy,r,[x,y]){
    if(!this.bypass||v<=0||vy||r)return [v,vy,r];
    const b=this.bypass,dx=b.x-x,past=dx<-(.86+b.d/2);
    const gap=(past?0:b.y)-y;
    if(past&&Math.abs(gap)<.032){
      this.bypass=null;
      return [v,vy,r];
    }
    let vx=Math.min(.70,v);
    if(past)vx=Math.min(vx,.21);
    else if(dx>.45&&Math.abs(gap)>.105)vx=Math.min(vx,Math.max(.10,(dx-.52)*.157/Math.abs(gap)));
    return [vx,Math.abs(gap)>.020?Math.max(-.18,Math.min(.18,gap*1.35)):0,0];
  }
}
