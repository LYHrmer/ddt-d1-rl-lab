// Rear range observations only. Register each fan at its exposure pose,
// then measure approach in a common frame so backing up isn't counted twice.
export class RearScan {
  constructor(){
    this.frames=[];
    this.stamp=-Infinity;
    this.points=[];
    this.nearest=Infinity;
    this.valid=false;
  }
  update(r){
    const {rearDepth:z,rearDepthTime:t,rearDepthPose:pose}=r;
    this.valid=Number.isFinite(t)&&Number.isFinite(r.t)&&t<=r.t+1e-6&&r.t-t<=.24&&
      Array.isArray(pose)&&pose.length===3&&pose.every(Number.isFinite)&&
      Array.isArray(z)&&z.length===33&&z.every(v=>Number.isFinite(v)&&v>=0&&v<=3);
    this.nearest=Infinity;
    if(!this.valid||t<this.stamp){
      this.frames=[];this.stamp=-Infinity;this.points=[];
      if(!this.valid)return;
    }
    if(t!==this.stamp){
      const [x,y,deg]=pose,a=deg*Math.PI/180;
      const u=x-.40*Math.cos(a),v=y-.40*Math.sin(a);
      this.points=[];
      for(let i=0;i<33;i++)if(z[i]<3){
        const phi=a+(100+i*5)*Math.PI/180;
        this.points.push({x:u+z[i]*Math.cos(phi),y:v+z[i]*Math.sin(phi),t});
      }
      this.frames=this.frames.filter(f=>t-f.t<=.31);
      this.frames.push({t,points:this.points});
      this.stamp=t;
    }
    for(const p of this.points)this.nearest=Math.min(this.nearest,Math.hypot(p.x-r.x,p.y-r.y));
  }
  // Project only the approaching component of the policy's planar command.
  // No timer, pedestrian identity, scripted steering direction or speed table.
  constrain(r,cmd,room,radius,limit){
    if(!this.valid){
      return {...cmd,speed:Math.max(0,cmd.speed),vy:0};
    }
    const a=r.yaw*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
    let {speed,vy}=cmd;
    for(const p of this.points){
      const dx=p.x-r.x,dy=p.y-r.y,d=Math.hypot(dx,dy);
      const nx=(dx*c+dy*s)/d,ny=(dy*c-dx*s)/d;
      const toward=speed*nx+vy*ny;
      if(toward<=0)continue;
      // A recent return must match in world space to contribute to range rate.
      let closing=0;
      for(const f of this.frames){
        const dt=p.t-f.t;
        if(dt<.09)continue;
        let prev=Infinity;
        for(const q of f.points)if(Math.hypot(q.x-p.x,q.y-p.y)<.15+1.8*dt)
          prev=Math.min(prev,Math.hypot(q.x-r.x,q.y-r.y));
        if(prev<Infinity){closing=Math.max(0,Math.min(1.6,(prev-d)/dt));break}
      }
      const bound=Math.max(0,(d-radius-.14)/1.80-closing);
      if(toward<=bound)continue;
      const weight=room*room;
      const scale=(toward-bound)/Math.max(1e-6,nx*nx+weight*ny*ny);
      speed=Math.min(limit,Math.max(-.4,speed-scale*nx));
      vy=Math.max(-.24,Math.min(.24,vy-scale*weight*ny));
    }
    return {...cmd,speed,vy};
  }
}
