// Only the renderer consumes this manifest. The policy and physics get no mesh data.
async function mountD1(T,rigs,paint,manifest,progress){
  function stl(bytes,scale=1){
    const view=new DataView(bytes),count=view.getUint32(80,true);
    if(84+50*count!==bytes.byteLength)throw Error('STL length');
    const vertices=new Float32Array(9*count);
    for(let i=0;i<count;i++)
      for(let j=0;j<9;j++)vertices[9*i+j]=scale*view.getFloat32(96+i*50+4*j,true);
    const shape=new T.BufferGeometry();
    shape.setAttribute('position',new T.BufferAttribute(vertices,3));
    shape.computeVertexNormals();
    return shape;
  }
  const shapes=new Map();
  const pending=Object.entries(manifest.files);
  const worker=async()=>{
    while(pending.length){
      const [name,[size,digest]]=pending.shift();
      let loaded=false;
      for(const root of manifest.roots){
        try{
          const response=await fetch(root+name,{signal:AbortSignal.timeout(180000),cache:'force-cache'});
          if(!response.ok)continue;
          const bytes=await response.arrayBuffer();
          if(bytes.byteLength!==size)continue;
          const hash=await crypto.subtle.digest('SHA-256',bytes);
          if(Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')!==digest)continue;
          shapes.set(name,stl(bytes));
          progress(shapes.size);
          loaded=true;
          break;
        }catch{}
      }
      if(!loaded)throw Error('下载或校验失败 '+name);
    }
  };
  await Promise.all([worker(),worker()]);
  const mounts=new Map(rigs.map(r=>[r.name,new T.Group()]));
  for(const [body,file,pos,[w,x,y,z]] of manifest.mounts){
    const tint=file.endsWith('foot.STL')?0x22303c:file.endsWith('calf.STL')?0x42586c:
      file.endsWith('hip.STL')?0x647c89:file==='docking_Link.STL'?0x344957:
      file==='funtion_Link.STL'?0x718999:0xe2e9ec;
    const mat=paint(tint);
    mat.flatShading=true;mat.side=T.DoubleSide;
    const mesh=new T.Mesh(shapes.get(file),mat);
    mesh.position.fromArray(pos);
    mesh.quaternion.set(x,y,z,w).normalize();
    mounts.get(body).add(mesh);
  }
  const base=mounts.get('base_link');
  const plate=Uint8Array.from(atob(manifest.plate),c=>c.charCodeAt(0));
  base.add(new T.Mesh(stl(plate.buffer,.001),paint(0x128f94)));
  // D435 proxy with the installed pitch, aperture and depth origin.
  const camera=new T.Group();
  camera.position.set(.4075,0,.1);
  camera.rotation.y=Math.PI/6;
  base.add(camera);
  const shell=new T.Mesh(new T.BoxGeometry(.02505,.09,.025),paint(0xb0c3cc));
  shell.position.set(-.008225,-.0175,0);camera.add(shell);
  const glass=new T.Mesh(new T.BoxGeometry(.0003,.081,.018),paint(0x071727));
  glass.position.set(.0044,-.0175,0);camera.add(glass);
  for(const y of [0,-.035,-.047]){
    const optic=new T.Mesh(new T.CylinderGeometry(.004,.004,.001,16),paint(0x507fa5));
    optic.rotation.z=Math.PI/2;optic.position.set(.0046,y,0);camera.add(optic);
  }
  for(const rig of rigs){
    const group=mounts.get(rig.name);
    if(!group.children.length)throw Error('Unbound link '+rig.name);
    group.traverse(m=>{if(m.isMesh)m.castShadow=m.receiveShadow=true});
    rig.add(group);
  }
  return mounts;
}
