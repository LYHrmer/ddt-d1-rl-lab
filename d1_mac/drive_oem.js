// Cache validated bytes only. Keys include the exact upstream digest and
// every cache hit is verified again before use. Private windows may deny CacheStorage.
globalThis.d1Verified=async function(urls,digest,size,transport){
  const validate=async bytes=>{
    if(size&&bytes.byteLength!==size)throw Error('D1 文件长度错误');
    const hash=await crypto.subtle.digest('SHA-256',bytes);
    if(Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')!==digest)
      throw Error('D1 文件校验失败');
    return bytes;
  };
  let cache,key;
  if(location.protocol!=='file:')try{
    key=new URL('./verified-d1/'+digest,location.href).href;
    cache=await caches.open('ddt-d1-verified-v1');
    const hit=await cache.match(key);
    if(hit)return await validate(await hit.arrayBuffer());
  }catch{}
  // A mirror may ignore Range and already be sending the whole STL.
  // Keep that connection, enforce the exact length and verify the digest.
  const whole=async (r,active)=>{
    active(45000);
    let bytes;
    if(size&&r.body){
      const reader=r.body.getReader(),out=new Uint8Array(size);
      let offset=0;
      for(;;){
        const {value,done}=await reader.read();
        if(done)break;
        if(!value.length)continue;
        if(offset+value.length>size)throw Error('D1 文件过长');
        out.set(value,offset);offset+=value.length;
        active(45000);
      }
      if(offset!==size)throw Error('D1 文件不完整');
      bytes=await validate(out.buffer);
    }else bytes=await validate(await r.arrayBuffer());
    return bytes;
  };
  // Use bounded ranges on the public site. Only verified bytes may persist.
  // A server ignoring Range falls through to the streaming whole-file path.
  const ids=transport?.parts?.[digest];
  if(ids&&location.protocol!=='file:'){
    const block=transport.block,out=new Uint8Array(size);
    const matches=async (bytes,sha,n)=>bytes.byteLength===n&&
      Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
        b=>b.toString(16).padStart(2,'0')).join('')===sha;
    const piece=async i=>{
      const start=i*block,end=Math.min(size,start+block),n=end-start,sha=ids[i];
      const part=new URL('./verified-d1/'+sha,location.href).href;
      if(cache)try{
        const hit=await cache.match(part);
        if(hit){
          const b=await hit.arrayBuffer();
          if(await matches(b,sha,n)){out.set(new Uint8Array(b),start);return}
        }
      }catch{}
      for(let j=0;j<3;j++){
        const ctrl=new AbortController();
        let timer;
        const active=ms=>{clearTimeout(timer);timer=setTimeout(()=>ctrl.abort(),ms)};
        active(35000+j*15000);
        try{
          const r=await fetch(urls[j%urls.length],{signal:ctrl.signal,cache:'no-store',
            headers:{Range:'bytes='+start+'-'+(end-1)}});
          if(r.status===200)return await whole(r,active);
          if(r.status!==206)continue;
          const b=await r.arrayBuffer();
          if(!await matches(b,sha,n))continue;
          out.set(new Uint8Array(b),start);
          if(cache)try{await cache.put(part,new Response(b))}catch{}
          return;
        }catch{}finally{clearTimeout(timer);ctrl.abort()}
      }
      throw Error('D1 分块失败');
    };
    try{
      let complete;
      for(let i=0;i<ids.length&&!complete;i++)complete=await piece(i);
      if(!complete)complete=await validate(out.buffer);
      if(cache)try{await cache.put(key,new Response(complete))}catch{}
      return complete;
    }catch{}
  }
  // A slow, progressing mesh must not lose its connection to a wall clock
  // deadline. Avoid racing two copies of a multi-megabyte STL on a thin link.
  for(let attempt=0;attempt<urls.length*2;attempt++){
    const ctrl=new AbortController();
    let timer;
    const active=ms=>{
      clearTimeout(timer);
      timer=setTimeout(()=>ctrl.abort(),ms);
    };
    try{
      active(attempt?30000:16000);
      const url=urls[attempt%urls.length];
      const r=await fetch(url,{signal:ctrl.signal,cache:attempt>=urls.length?'reload':'default'});
      if(!r.ok)throw Error('HTTP '+r.status);
      const bytes=await whole(r,active);
      if(cache)try{await cache.put(key,new Response(bytes))}catch{}
      return bytes;
    }catch{}finally{clearTimeout(timer);ctrl.abort()}
  }
  throw Error('D1 上游下载或校验失败');
};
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
  const pending=Object.entries(manifest.files).sort((a,b)=>b[1][0]-a[1][0]);
  const worker=async()=>{
    while(pending.length){
      const [name,[size,digest]]=pending.shift();
      const bytes=await globalThis.d1Verified(manifest.roots.map(root=>root+name),digest,size,manifest.transport);
      shapes.set(name,stl(bytes));
      progress(shapes.size);
    }
  };
  const results=await Promise.allSettled([worker(),worker(),worker()]);
  if(shapes.size!==Object.keys(manifest.files).length)
    throw results.find(r=>r.status==='rejected').reason;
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
