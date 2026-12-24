// Scoring only. Use both rigid bodies' point velocities even if one is a loose
// rock. Contact identity, absolute position and slip do not enter the policy.
export class TractionMetrics {
  energy=0;
  load=0;
  lateral=0;
  count=0;
  rear_max_mm=0;
  rear_updates=0;
  record(route,sim,nav){
    for(const z of nav.quad.correction){
      const mm=1000*Math.abs(z);
      this.rear_max_mm=Math.max(this.rear_max_mm,mm);
      if(mm>.1)this.rear_updates++;
    }
    const {M,m,d,wheels,rot,jac,contactForce}=sim;
    if(!['quad_rocks','quad_cross'].includes(route.id)||d.qpos[0]<1.55||d.qpos[0]>=6.95)return;
    const vy=(rot[0]*d.qvel[1]-rot[3]*d.qvel[0])/Math.max(.25,Math.hypot(rot[0],rot[3]));
    this.lateral+=vy*vy;
    this.count++;
    const contacts=d.contact;
    try {
      for(let i=0;i<d.ncon;i++){
        const c=contacts.get(i);
        try {
          const a=c.geom1,b=c.geom2;
          const wheel=wheels.includes(a)?a:wheels.includes(b)?b:-1;
          if(c.efc_address<0||wheel<0)continue;
          M.mj_contactForce(m,d,i,contactForce);
          const fn=contactForce.GetView()[0];
          if(fn<=0)continue;
          const R=d.geom_xmat.subarray(9*wheel,9*wheel+9),point=Array.from(c.pos);
          let dv=0;
          for(const id of [a,b]){
            const body=m.geom_bodyid[id];
            if(!body)continue;
            M.mj_jac(m,d,jac,null,point,body);
            const J=jac.GetView(),v=d.qvel,n=m.nv;
            let along=0;
            for(let k=0;k<3;k++){
              let val=0;
              for(let j=0;j<n;j++)val+=J[n*k+j]*v[j];
              along+=R[3*k+2]*val;
            }
            dv+=id===a?along:-along;
          }
          this.energy+=fn*dv*dv;
          this.load+=fn;
        } finally {c.delete()}
      }
    } finally {contacts.delete()}
  }
  finish(events){
    return {early:events.filter(e=>e.early).length,
            lateral_rms_mps:this.count?Math.sqrt(this.lateral/this.count):null,
            slip_rms_mps:this.load?Math.sqrt(this.energy/this.load):null,
            rear_max_mm:this.rear_max_mm,rear_updates:this.rear_updates};
  }
}
