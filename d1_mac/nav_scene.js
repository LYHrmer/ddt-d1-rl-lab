// Visual overlays only. The collision boxes, planner and floor map all use
// the same station layout carried by the simulator.
export function stationView(T,scene,part,paint){
  const marks=new T.Group();
  scene.add(marks);
  const obstacles=[];
  let lastPath=null;
  const solid=tint=>new T.MeshBasicMaterial({color:tint});
  // Recess the bin walls and handles inside the contact box. The orange
  // moulded rims and the hazard band reach its true outer dimensions.
  function crate(trim,w,d,h){
    const orange=0xea630f,coal=0x222b33;
    trim(w,d,h*.08,h*.04,coal);
    trim(w-.032,d-.032,h*.34,h*.25,orange).castShadow=true;
    trim(w,d,h*.04,h*.44,coal);
    const band=trim(w,d,h*.19,h*.555,0xffffff);
    const tile=document.createElement('canvas');tile.width=tile.height=128;
    const c=tile.getContext('2d');
    c.fillStyle='#ff9f16';c.fillRect(0,0,128,128);
    c.fillStyle='#161c24';
    for(const x of [-128,0]){
      c.beginPath();c.moveTo(x,128);c.lineTo(x+64,128);
      c.lineTo(x+192,0);c.lineTo(x+128,0);c.fill();
    }
    const map=new T.CanvasTexture(tile);
    map.wrapS=map.wrapT=T.RepeatWrapping;map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
    // Use metric UVs so the diagonals meet at the same angle on all sides.
    const {position,normal,uv}=band.geometry.attributes;
    for(let i=0;i<position.count;i++){
      const x=position.getX(i),y=position.getY(i);
      const u=normal.getX(i)*y-normal.getY(i)*x;
      uv.setXY(i,u/.15,position.getZ(i)/.15);
    }
    band.material.map=map;
    trim(w,d,h*.04,h*.67,coal);
    trim(w-.032,d-.032,h*.23,h*.805,orange).castShadow=true;
    for(const s of [-1,1]){
      // Recessed hand grips and reinforcing ribs on each face.
      trim(.011,.4*d,.04,h*.82,coal,s*(w/2-.0105),0);
      trim(.4*w,.011,.04,h*.82,coal,0,s*(d/2-.0105));
      for(const t of [-1,1]){
        trim(.016,.026,h*.34,h*.25,0xff8426,s*(w/2-.008),t*d*.32);
        trim(.026,.016,h*.34,h*.25,0xff8426,s*w*.32,t*(d/2-.008));
      }
    }
    trim(w,d,h*.055,h*.9475,coal).castShadow=true;
    trim(w-.044,d-.044,h*.025,h*.9875,0xff8426);
  }
  function furniture(road,boxes,surfaces=[]){
    obstacles.length=0;
    marks.position.z=surfaces.length?.025:0;
    // Match the individual ramp angles, joints and tactile ribs from the
    // collision model. Paint only on the raised parts, never across gaps.
    for(const {kind,parts} of surfaces){
      for(const [i,{pos,size,quat}] of parts.entries()){
        const color={threshold:0x7c93a4,ramp:0x7bb0b7,curb:0xc19a69,
          pavers:i%2?0x80929d:0x9baab3,tactile:i?0xffca47:0xd29119,
          hump:0x263e50,cable:0x353438}[kind];
        const mat=paint(color,.8);
        if(kind==='hump'||kind==='cable'||kind==='threshold'){
          const tile=document.createElement('canvas');tile.width=tile.height=64;
          const c=tile.getContext('2d');
          c.fillStyle=kind==='threshold'?'#627787':'#253641';
          c.fillRect(0,0,64,64);
          c.fillStyle=kind==='threshold'?'#c2d3e0':'#ffbb2b';
          if(kind==='threshold'){
            for(const x of [5,15,45,55])c.fillRect(x,0,3,64);
          }else c.fillRect(0,0,64,32);
          const map=new T.CanvasTexture(tile);
          map.wrapS=map.wrapT=T.RepeatWrapping;map.repeat.y=Math.round(size[1]*3.5);
          map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
          mat.map=map;mat.color.setHex(0xffffff);
        }
        const mesh=part(road,new T.BoxGeometry(...size.map(a=>a*2)),mat,...pos);
        const [w,x,y,z]=quat;
        mesh.quaternion.set(x,y,z,w);mesh.receiveShadow=true;
      }
    }
    for(const {x,y,z,hx,hy,hz,kind} of boxes){
      const wall=kind==='wall',gate=kind==='gate',desk=kind==='desk';
      const shop=kind==='shop',divider=kind==='divider';
      const pieces=[];
      const trim=(w,d,h,alt,color,dx=0,dy=0)=>{
        const m=part(road,new T.BoxGeometry(w,d,h),paint(color),x+dx,y+dy,alt);
        m.receiveShadow=true;
        pieces.push(m);
        return m;
      };
      const w=hx*2,d=hy*2,top=z+hz;
      if(kind==='temporary'){
        crate(trim,w,d,top);
        obstacles.push({pieces,box:new T.Box3(
          new T.Vector3(x-hx,y-hy,0),new T.Vector3(x+hx,y+hy,top))});
        continue;
      }
      trim(w,d,2*hz-.04,z,wall?0x8298a8:gate?0x526c81:desk?0x195465:shop?0x635883:divider?0x9aafbe:0xe1eaf0).castShadow=true;
      trim(w+.003,d+.003,.10,.05,0x30465b);
      trim(w+.006,d+.006,.05,top-.025,wall?0x526c81:0xeff6f4);
      trim(w+.004,d+.004,wall?.06:.11,top*(wall?.68:.78),gate?0x36dcc1:desk?0x43d2c6:shop?0xf5b055:0x007e85);
      if(gate){
        for(const side of [-1,1]){
          trim(.25,.26,.012,top+.006,0x183344,side*(hx-.21));
          trim(.14,.04,.014,top+.013,0x44facc,side*(hx-.21));
          trim(.01,.21,.047,top-.15,0x41f6bc,side*hx);
        }
      }else if(desk||shop||(divider&&hy>1.4)){
        const sign=document.createElement('canvas');sign.width=512;sign.height=128;
        const c=sign.getContext('2d');
        c.fillStyle=shop?'#342c4d':'#153648';c.fillRect(0,0,512,128);
        c.fillStyle='#e2fff8';c.textAlign='center';c.textBaseline='middle';
        const label=desk?'服务台   INFO':shop?'便利店   SHOP':'换乘通道   0'+([6,18,31,47].indexOf(x)+1);
        c.font='600 64px system-ui';c.fillText(label,256,64);
        const map=new T.CanvasTexture(sign);map.colorSpace=T.SRGBColorSpace;
        for(const s of [-1,1]){
          const face=part(road,new T.PlaneGeometry(1.28,.32),new T.MeshBasicMaterial({map}),x+s*(hx+.003),y,desk?.49:shop?1.37:.87);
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
