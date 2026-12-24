// Visual overlays only. The collision boxes, planner and floor map all use
// the same station layout carried by the simulator.
export function stationView(T,scene,part,paint){
  const marks=new T.Group();
  scene.add(marks);
  const obstacles=[];
  let lastPath=null;
  const solid=tint=>new T.MeshBasicMaterial({color:tint});
  function furniture(road,boxes){
    obstacles.length=0;
    for(const {x,y,z,hx,hy,hz,kind} of boxes){
      const wall=kind==='wall',gate=kind==='gate',desk=kind==='desk';
      const pieces=[];
      const trim=(w,d,h,alt,color,dx=0,dy=0)=>{
        const m=part(road,new T.BoxGeometry(w,d,h),paint(color),x+dx,y+dy,alt);
        m.receiveShadow=true;
        pieces.push(m);
        return m;
      };
      const w=hx*2,d=hy*2,top=z+hz;
      trim(w,d,2*hz-.04,z,wall?0x8298a8:gate?0x526c81:desk?0x195465:0xe1eaf0).castShadow=true;
      trim(w+.003,d+.003,.10,.05,0x30465b);
      trim(w+.006,d+.006,.05,top-.025,wall?0x526c81:0xeff6f4);
      trim(w+.004,d+.004,wall?.06:.11,top*(wall?.68:.78),gate?0x36dcc1:desk?0x43d2c6:0x007e85);
      if(gate){
        for(const side of [-1,1]){
          trim(.25,.26,.012,top+.006,0x183344,side*(hx-.21));
          trim(.14,.04,.014,top+.013,0x44facc,side*(hx-.21));
          trim(.01,.21,.047,top-.15,0x41f6bc,side*hx);
        }
      }else if(desk){
        const sign=document.createElement('canvas');sign.width=512;sign.height=128;
        const c=sign.getContext('2d');
        c.fillStyle='#153648';c.fillRect(0,0,512,128);
        c.fillStyle='#e2fff8';c.textAlign='center';c.textBaseline='middle';
        c.font='600 64px system-ui';c.fillText('服务台   INFO',256,64);
        const map=new T.CanvasTexture(sign);map.colorSpace=T.SRGBColorSpace;
        for(const s of [-1,1]){
          const face=part(road,new T.PlaneGeometry(1.28,.32),new T.MeshBasicMaterial({map}),x+s*(hx+.003),y,.49);
          face.rotation.set(Math.PI/2,0,s*Math.PI/2,'ZXY');
          pieces.push(face);
        }
      }else if(!wall){
        trim(w+.004,d+.004,.03,top*.72,0x0d7482);
      }
      obstacles.push({pieces,box:new T.Box3(
        new T.Vector3(x-hx-.14,y-hy-.14,0),new T.Vector3(x+hx+.14,y+hy+.14,top+.10))});
    }
  }
  function itinerary(path){
    if(path===lastPath)return;
    lastPath=path;
    for(const m of marks.children){m.geometry.dispose();m.material.dispose()}
    marks.clear();
    if(!path?.length)return;
    for(let j=1;j<path.length;j++){
      const a=path[j-1],b=path[j],len=Math.hypot(b.x-a.x,b.y-a.y);
      if(len<.01)continue;
      const heading=Math.atan2(b.y-a.y,b.x-a.x);
      for(const [width,z,color] of [[.113,.005,0x076766],[.061,.006,0x32f7cc]]){
        const strip=part(marks,new T.PlaneGeometry(len,width),solid(color),(a.x+b.x)/2,(a.y+b.y)/2,z);
        strip.rotation.z=heading;
      }
      for(let s=.68;s<len-.25;s+=1.35){
        const x=a.x+(b.x-a.x)*s/len,y=a.y+(b.y-a.y)*s/len;
        const arrow=part(marks,new T.CircleGeometry(.128,3),solid(0x047470),x,y,.008);
        arrow.rotation.z=heading;
      }
    }
    const {x,y}=path.at(-1);
    part(marks,new T.RingGeometry(.32,.42,48),solid(0xd88519),x,y,.011);
    part(marks,new T.RingGeometry(.34,.398,48),solid(0xffcf5e),x,y,.012);
    const beam=new T.MeshBasicMaterial({color:0xffb32f,transparent:true,opacity:.21,depthWrite:false,side:T.DoubleSide});
    part(marks,new T.CylinderGeometry(.37,.37,.8,48,1,true),beam,x,y,.40).rotation.x=Math.PI/2;
  }
  function update(path,camera,position){
    itinerary(path);
    if(!path){obstacles.length=0;return}
    const ray=new T.Ray(camera.position,position.clone().sub(camera.position).normalize());
    const limit=camera.position.distanceTo(position),hit=new T.Vector3();
    for(const {box,pieces} of obstacles){
      // Cut away foreground furniture if the chase camera is behind a column.
      const fade=box.containsPoint(ray.origin)||
        (ray.intersectBox(box,hit)&&hit.distanceTo(ray.origin)<limit);
      for(const m of pieces){
        const mat=m.material;
        if(mat.transparent===!!fade)continue;
        mat.transparent=!!fade;mat.opacity=fade?.13:1;mat.depthWrite=!fade;mat.needsUpdate=true;
      }
    }
  }
  return {furniture,update};
}
