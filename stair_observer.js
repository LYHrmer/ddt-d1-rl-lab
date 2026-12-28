// Sample pre-contact flexion and loaded treads at the 2 ms physics step.
// Every wheel must have left the previous support and flexed anew.
// This is a live drive, so it has no parking score.
export function audit(M,sim,edges,force) {
  const events=edges.map((_,r)=>sim.wheels.map(()=>({
    armed:r===0, released:r===0, flex:false, touched:false,
    air:0, active:false, crossed:false, loaded:false,
    upward:0, normal:0, edgeMM:null, maxAir:0
  })));
  const platforms=new Map(edges.map(({name},r)=>[sim.geometry.findIndex(g=>g.name===name),r]));
  const track=(m,d)=>{
    if(d.qpos[0]<edges[0].x-.7)return;
    const contacts=d.contact;
    for(let i=0;i<d.ncon;i++){
      const c=contacts.get(i);
      const r=platforms.get(c.geom1)??platforms.get(c.geom2);
      if(r!==undefined && c.efc_address>=0){
        const w=platforms.has(c.geom1)?c.geom2:c.geom1;
        const j=sim.wheels.indexOf(w);
        if(j!==-1){
          const ev=events[r][j];
          ev.touched=true;
          // MuJoCo resolves contact force in a local frame acting on geom2.
          // Integrate positive world vertical support only before axle crossing.
          if(!ev.crossed && d.geom_xpos[3*w]<edges[r].x){
            M.mj_contactForce(m,d,i,force);
            const f=force.GetView(), rot=c.frame;
            const z=(f[0]*rot[2]+f[1]*rot[5]+f[2]*rot[8])*(c.geom2===w?1:-1);
            ev.upward+=.002*Math.max(0,z);
            ev.normal+=.002*Math.max(0,f[0]);
          }
          if(!ev.loaded && Math.abs(c.frame[2])>=.7 && Math.abs(c.pos[2]-edges[r].top)<=.010 && d.geom_xpos[3*w]>=edges[r].x){
            M.mj_contactForce(m,d,i,force);
            if(force.GetView()[0]>=1){
              ev.loaded=true;
              if(r+1<events.length)events[r+1][j].armed=true;
            }
          }
        }
      }
      c.delete();
    }
    contacts.delete();
    for(let j=0;j<4;j++){
      const w=sim.wheels[j],x=d.geom_xpos[3*w],z=d.geom_xpos[3*w+2]-.087;
      const flex=-applied[j<2?1:4]>.05;
      for(let r=0;r<edges.length;r++){
        const e=events[r][j],edge=edges[r];
        if(e.crossed)continue;
        if(x>=edge.x){e.crossed=true;e.edgeMM=(z-edge.top)*1000;continue}
        if(e.armed && !flex)e.released=true;
        if(!e.armed || e.touched || x<edge.x-.28){e.air=0;continue}
        if(e.released && flex)e.flex=true;
        e.air=e.flex && z>edge.base+.010?e.air+2:0;
        e.maxAir=Math.max(e.maxAir,e.air);
        if(e.air>=20)e.active=true;
      }
    }
  };
  let applied=Array(6).fill(0);
  // MuJoCo applies the previous command, with one control period of delay.
  return {events,track,setDelta:delta=>{applied=delta}};
}

// Only used on the dedicated four-step trial. No feedback into the policy.
// Capture the actual delayed knee requests and latch all metrics at the same
// finish line as the paired trials, before the driver rolls on to the far end.
export function stairObserver(sim,profile,measure=false){
  const edges=profile.flatMap(([x,top],i,a)=>{
    const p=a[i-1];
    return p&&p[0]===x&&top>p[1]?[{x,top,base:p[1],name:'ground_'+(i+1)}]:[];
  });
  if(edges.length!==4)throw Error('Expected four risers');
  const {events,track,setDelta}=audit(sim.M,sim,edges,sim.contactForce);
  let complete=false,peak=0,tractionN=[0,0],front=0,rear=0;
  const impulse=Array(7).fill(0);
  return {
    sample(){
      if(complete)return;
      const u=sim.applied;
      setDelta([0,.4*u[2],0,0,.4*u[10],0]);
      track(sim.m,sim.d);
      if(measure){
        const f=impulse[0],r=impulse[1];
        tractionStep(sim,impulse);
        if(sim.d.qpos[0]>=edges[0].x-.5&&sim.d.qpos[0]<=edges.at(-1).x+.5){
          front+=impulse[0]-f;
          rear+=impulse[1]-r;
        }
      }
    },
    tick(){
      if(complete)return;
      if(measure){
        tractionN=[(impulse[0]-impulse[2])/.02,(impulse[1]-impulse[3])/.02];
        impulse.fill(0);
      }
      peak=Math.max(peak,Math.abs(sim.pitch)*180/Math.PI);
      complete=sim.d.qpos[0]>=edges.at(-1).x+.70;
    },
    snapshot(){
      const steps=events.map(row=>!row.every(e=>e.crossed)?0:row.every(e=>e.active)?2:1);
      const impulse=events.flat().reduce((sum,e)=>sum+e.upward,0);
      return {steps,impulse,peak,complete,...(measure?{tractionN,positiveNs:[front,rear]}:{})};
    }
  };
}

// The two tangential rows of MuJoCo's contact basis are already expressed
// in world coordinates. Project onto the robot's horizontal forward axis.
// geom2 receives the reported force; geom1 receives its opposite.
export function tangent(f,r,fx,fy,second){
  return (second?1:-1)*(f[1]*(fx*r[3]+fy*r[4])+f[2]*(fx*r[6]+fy*r[7]));
}
export function axleTraction(sim){
  const {M,m,d,wheels,contactForce}=sim;
  const r=sim.rot,L=Math.max(1e-9,Math.hypot(r[0],r[3]));
  const fx=r[0]/L,fy=r[3]/L;
  let front=0,rear=0;
  const contacts=d.contact;
  try{
    for(let i=0;i<d.ncon;i++){
      const c=contacts.get(i);
      try{
        if(c.efc_address<0)continue;
        const a=wheels.indexOf(c.geom1),b=wheels.indexOf(c.geom2);
        // Only external terrain contact, no tangential reaction between robot parts.
        if(a<0&&b<0||m.geom_bodyid[b>=0?c.geom1:c.geom2]!==0)continue;
        M.mj_contactForce(m,d,i,contactForce);
        const value=tangent(contactForce.GetView(),c.frame,fx,fy,b>=0);
        if(Math.max(a,b)<2)front+=value;else rear+=value;
      }finally{c.delete()}
    }
  }finally{contacts.delete()}
  return [front,rear];
}

// Integrate only post-solve forces, with separate positive and negative
// impulses. Opposing axle demands can cancel even at high absolute traction.
export function tractionStep(sim,impulse){
  const [front,rear]=axleTraction(sim);
  impulse[0]+=.002*Math.max(0,front);
  impulse[1]+=.002*Math.max(0,rear);
  impulse[2]+=.002*Math.max(0,-front);
  impulse[3]+=.002*Math.max(0,-rear);
  if(front*rear<0)impulse[4]+=.002*Math.min(Math.abs(front),Math.abs(rear));
  impulse[5]+=.002*front*front;
  impulse[6]+=.002*rear*rear;
  // Positive front traction left after cancelling simultaneous rear braking.
  if(impulse.length>7)impulse[7]+=.002*Math.max(0,front+Math.min(0,rear));
}
