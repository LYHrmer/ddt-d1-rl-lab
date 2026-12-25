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
export function stairObserver(sim,profile){
  const edges=profile.flatMap(([x,top],i,a)=>{
    const p=a[i-1];
    return p&&p[0]===x&&top>p[1]?[{x,top,base:p[1],name:'ground_'+(i+1)}]:[];
  });
  if(edges.length!==4)throw Error('Expected four risers');
  const {events,track,setDelta}=audit(sim.M,sim,edges,sim.contactForce);
  let complete=false,peak=0;
  return {
    sample(){
      if(complete)return;
      const u=sim.applied;
      setDelta([0,.4*u[2],0,0,.4*u[10],0]);
      track(sim.m,sim.d);
    },
    tick(){
      if(complete)return;
      peak=Math.max(peak,Math.abs(sim.pitch)*180/Math.PI);
      complete=sim.d.qpos[0]>=edges.at(-1).x+.70;
    },
    snapshot(){
      const steps=events.map(row=>!row.every(e=>e.crossed)?0:row.every(e=>e.active)?2:1);
      const impulse=events.flat().reduce((sum,e)=>sum+e.upward,0);
      return {steps,impulse,peak,complete};
    }
  };
}
