// Visual overlays only. The collision boxes, planner and floor map all use
// the same station layout carried by the simulator.
export function stationView(T,scene,part,paint){
  const marks=new T.Group();
  scene.add(marks);
  const obstacles=[];
  let lastPath=null;
  const solid=tint=>new T.MeshBasicMaterial({color:tint});
  // At whole-station scale the real D1 projects to only a few pixels.
  // These visual markers are screen-sized and have no contact geometry.
  const badges=[],locator=new T.Group();
  scene.add(locator);
  const overlay=color=>new T.MeshBasicMaterial({color,depthTest:false,depthWrite:false});
  part(locator,new T.CircleGeometry(.5,32),overlay(0x135eb2)).renderOrder=10;
  part(locator,new T.RingGeometry(.46,.50,32),overlay(0xe7f6ff)).renderOrder=11;
  part(locator,new T.CircleGeometry(.35,3),overlay(0xffffff)).renderOrder=12;
  locator.visible=false;
  // Movers have their own meshes. The floor, furniture and route geometry
  // stay cached while each moving body's pose follows the physics packets.
  const actors=[];
  function cart(index){
    const body=new T.Group(),wheels=[],lights=[],arrows=[];
    scene.add(body);
    const navy=0x15304b,steel=0x94adbf,blue=index%2?0x6e57cb:0x1467cc;
    const panel=(w,d,h,x,y,z,tint)=>{
      const mesh=part(body,new T.BoxGeometry(w,d,h),paint(tint),x,y,z);
      mesh.receiveShadow=true;
      return mesh;
    };
    // Physical footprint is 0.48 × 0.48 × 0.80 m. Two cargo trays sit on a
    // low reversible chassis with rubber wheels and a pair of signal bars.
    const radius=.07;
    panel(.46,.36,.10,0,0,.127,navy);
    panel(.48,.472,.066,0,0,.21,steel);
    panel(.45,.45,.042,0,0,.264,navy);
    for(const h of [.392,.634]){
      panel(.432,.432,.214,0,0,h,blue).castShadow=true;
      panel(.46,.46,.028,0,0,h+.121,navy);
    }
    panel(.444,.444,.03,0,0,.784,0xe0ecf5);
    for(const sign of [-1,1]){
      const lamp=part(body,new T.BoxGeometry(.010,.31,.033),solid(0xffffff),sign*.235,0,.15);
      lights.push({sign,lamp});
      panel(.454,.004,.034,0,sign*.238,.216,0xffca39);
      for(const end of [-1,1]){
        // Spin the hub markings but keep the faceted tyre tangent to the floor.
        part(body,new T.CylinderGeometry(radius,radius,.052,20),paint(0x202a33),
          end*.151,sign*.207,radius).castShadow=true;
        const wheel=new T.Group();body.add(wheel);
        wheel.position.set(end*.151,sign*.207,radius);
        part(wheel,new T.CylinderGeometry(.04,.04,.004,16),paint(steel),0,sign*.028,0);
        part(wheel,new T.BoxGeometry(.059,.003,.011),paint(navy),0,sign*.0315,0);
        wheels.push(wheel);
        panel(.018,.018,.457,end*.213,sign*.213,.514,steel);
      }
      // The same high-contrast markings are readable from either side.
      const label=document.createElement('canvas');label.width=256;label.height=112;
      const ctx=label.getContext('2d');
      ctx.fillStyle='#15304b';ctx.fillRect(0,0,256,112);
      ctx.fillStyle='#f1f9ff';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.font='bold 60px system-ui';ctx.fillText('AGV '+(index+1),128,56);
      const map=new T.CanvasTexture(label);map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
      const plate=part(body,new T.PlaneGeometry(.34,.149),new T.MeshBasicMaterial({map}),0,sign*.217,.64);
      plate.rotation.set(Math.PI/2,0,sign===1?Math.PI:0,'ZXY');
      for(const h of [.388,.634])panel(.012,.17,.036,sign*.219,0,h+.046,navy);
    }
    // Side and roof arrows reverse with travel, without spinning the chassis.
    const shape=new T.Shape();
    shape.moveTo(-.12,-.026);shape.lineTo(.014,-.026);shape.lineTo(.014,-.069);
    shape.lineTo(.12,0);shape.lineTo(.014,.069);shape.lineTo(.014,.026);
    shape.lineTo(-.12,.026);shape.closePath();
    for(const side of [-1,0,1]){
      const arrow=part(body,new T.ShapeGeometry(shape),solid(side?0xffffff:navy),
        0,side*.217,side?.392:.8);
      arrow.rotation.x=-side*Math.PI/2;
      arrows.push(arrow);
    }
    return {body,wheels,lights,arrows,radius};
  }
  // A small articulated model for each commuter. Each rigid section is one
  // mesh with vertex colours, including seams and accessories.
  function commuter(index){
    const body=new T.Group();
    scene.add(body);
    const looks=[
      [0xe05934,0x243e54,0x2c2130,0xf1b387,0xf3e8cd,0x18324d],
      [0x2267bc,0xc29662,0x322424,0xb46f49,0x273847,0x803e29],
      [0x398573,0x2f3440,0x4c2b1c,0xe49a72,0xdca84b,0],
      [0xffb72e,0x305580,0x201827,0xf1bc8d,0xf7efe2,0x604483],
      [0x855bb4,0x13384c,0x392a26,0xce8056,0x272335,0],
      [0xdb4964,0x463a41,0x4f302a,0xd88d63,0x192c47,0x594951],
      [0x1f4764,0x6884a0,0x272430,0xf2b78c,0xe6e7e1,0x9c4c34],
      [0xe9d6b6,0x484973,0x312422,0x935438,0x7d4f34,0x21354e],
      [0x50764a,0x5c433d,0x463430,0xd08158,0x1a292c,0],
      [0x66a9ce,0x223248,0x1b232f,0xf1bb8c,0x364963,0x6a4461],
      [0xb75635,0x433d43,0x291922,0xba6f49,0x212936,0],
      [0x37476c,0x9a8573,0x322626,0xe6a175,0x35424b,0xd99432],
    ];
    const [coat,trousers,hair,skin,shoe,bag]=looks[index%looks.length];
    const ink=0x182a3e,white=0xf3f0df,trim=0x263d5b;
    const cloth=new T.MeshStandardMaterial({vertexColors:true,roughness:.88});
    function segment(parent,x,y,z,draw){
      const xyz=[],rgb=[];
      // Cross sections are [height, front radius, side radius, forward offset].
      function shape(color,rings,offset=0,n=10){
        const tint=new T.Color(color);
        const triangle=(a,b,c)=>{
          xyz.push(...a,...b,...c);
          for(let k=0;k<3;k++)rgb.push(tint.r,tint.g,tint.b);
        };
        let last;
        for(const [h,w,d,dx=0] of rings){
          const ring=Array.from({length:n},(_,i)=>{
            const t=i*2*Math.PI/n;
            return [dx+w*Math.cos(t),offset+d*Math.sin(t),h];
          });
          for(let i=0;i<n;i++){
            const j=(i+1)%n;
            if(last){
              triangle(last[i],last[j],ring[j]);
              triangle(last[i],ring[j],ring[i]);
            }else triangle([dx,offset,h],ring[j],ring[i]);
            if(h===rings.at(-1)[0])triangle([dx,offset,h],ring[i],ring[j]);
          }
          last=ring;
        }
      }
      draw(shape);
      const geometry=new T.BufferGeometry();
      geometry.setAttribute('position',new T.Float32BufferAttribute(xyz,3));
      geometry.setAttribute('color',new T.Float32BufferAttribute(rgb,3));
      geometry.computeVertexNormals();
      const m=part(parent,geometry,cloth,x,y,z);
      m.castShadow=m.receiveShadow=true;
      return m;
    }
    const torso=segment(body,0,0,0,shape=>{
      shape(trousers,[[-.072,.078,.11],[.033,.103,.163],[.11,.087,.14]]);
      const hem=[2,7,9].includes(index)?-.105:0;
      shape(coat,[[hem,.121,.162],[.08,.117,.16],[.275,.116,.156],
        [.405,.132,.193],[.468,.107,.19],[.501,.075,.087]]);
      shape(trim,[[hem-.005,.124,.164],[hem+.025,.123,.163]]);
      shape(skin,[[.465,.058,.061],[.594,.057,.06,.011]]);
      shape(index%2?ink:white,[[.475,.091,.103],[.516,.075,.082]]);
      shape(white,[[.094,.007,.007,.118],[.28,.007,.007,.117],[.4,.007,.007,.133],[.49,.007,.007,.091]]);
      if(bag){
        shape(bag,[[.11,.065,.119,-.148],[.14,.09,.134,-.141],[.395,.083,.125,-.14],[.465,.053,.095,-.13]]);
        shape(trim,[[.137,.028,.101,-.21],[.275,.034,.104,-.21],[.303,.024,.094,-.208]]);
        shape(white,[[.246,.006,.055,-.244],[.261,.006,.056,-.244]]);
        for(const s of [-1,1])
          shape(bag,[[.115,.031,.023,.037],[.28,.021,.025,.084],[.416,.024,.023,.101],[.503,.044,.023]],s*.108);
      }else{
        // High-visibility sleeve patch and scarf.
        shape(index===2?0xf1c372:0xeebccb,[[.426,.131,.119],[.492,.135,.143],[.528,.093,.09]]);
      }
    });
    const head=segment(torso,.016,0,.52,shape=>{
      shape(skin,[[.027,.051,.053,.043],[.074,.102,.082,.021],[.159,.106,.095,.017],
        [.213,.095,.088,.009],[.255,.064,.064]]);
      for(const s of [-1,1]){
        shape(skin,[[.086,.016,.009],[.112,.023,.018],[.137,.016,.011]],s*.088,6);
        shape(hair,[[.119,.005,.007,.112],[.136,.005,.008,.112]],s*.039,6);
      }
      shape(skin,[[.089,.014,.014,.117],[.108,.017,.011,.12],[.133,.012,.012,.11]],0,6);
      shape(hair,[[[2,4,5,9].includes(index)?-.015:.063,.052,.078,-.061],
        [.13,.069,.102,-.047],[.188,.082,.102,-.031],[.237,.102,.093]]);
      shape(hair,[[.163,.123,.099,.009],[.222,.119,.107],[.266,.085,.078,-.011],[.281,.041,.035,-.018]]);
      if([1,3,6,10].includes(index)){
        shape(index===1||index===10?ink:coat,[[.182,.136,.116],[.244,.13,.11],[.279,.078,.066],[.286,.026,.032]]);
        shape(ink,[[.174,.077,.114,.109],[.191,.085,.11,.106]]);
      }
      if([0,4,7,9].includes(index))shape(hair,[[.172,.046,.048,-.105],[.232,.065,.071,-.107],[.295,.029,.031,-.115]]);
    });
    const sides=[-1,1].map(s=>{
      const arm=segment(torso,0,s*.188,.42,shape=>{
        shape(coat,[[-.282,.052,.052],[-.15,.062,.062],[0,.068,.067],[.046,.04,.042]],0,8);
        if(!bag)shape(white,[[-.129,.066,.064],[-.103,.065,.066]],0,8);
      });
      arm.rotation.x=.093*s;
      const forearm=segment(arm,0,0,-.27,shape=>{
        shape(coat,[[-.25,.045,.045],[-.11,.053,.051],[.024,.05,.051]],0,8);
        shape(trim,[[-.263,.046,.045],[-.231,.048,.047]],0,8);
        shape(skin,[[-.373,.018,.021,.016],[-.324,.042,.033,.01],[-.252,.037,.035]],0,8);
      });
      const thigh=segment(body,0,s*.088,0,shape=>
        shape(trousers,[[-.429,.059,.058],[-.285,.073,.068],[-.114,.083,.077],[.036,.082,.075]]));
      const shin=segment(thigh,0,0,-.398,shape=>{
        shape(trousers,[[-.387,.053,.055],[-.164,.068,.064,-.009],[-.046,.064,.065],[.036,.059,.061]]);
        shape(trim,[[-.384,.058,.059],[-.35,.056,.057]]);
      });
      const foot=segment(shin,0,0,-.398,shape=>{
        shape(white,[[-.086,.13,.051,.059],[-.06,.135,.055,.058]]);
        shape(shoe,[[-.061,.135,.055,.058],[-.026,.125,.052,.049],[.029,.077,.053],[.04,.065,.051]]);
        shape(trim,[[-.032,.017,.052,.078],[.019,.014,.044,.041]]);
      });
      return {arm,forearm,thigh,shin,foot};
    });
    const shadow=part(body,new T.CircleGeometry(1,20),
      new T.MeshBasicMaterial({color:0x32475a,transparent:true,opacity:.2,depthWrite:false}),0,0,.004);
    shadow.scale.set(.29,.19,1);
    // Distance drives the gait. Move each planted foot backwards by exactly
    // the distance advanced by the root, then swing through with toe clearance.
    let phase=0,amp=0,stamp=-1;
    function pose(x,y,z,time,angle,speed,fade){
      const dt=time-stamp;
      if(time===0||stamp<0||dt<0||dt>.35){
        phase=index*.39; amp=0;body.rotation.z=angle;
      }else if(dt>0){
        phase+=Math.hypot(x-body.position.x,y-body.position.y)/.54;
        amp+=Math.min(1,dt*7)*(Math.min(1,speed/.48)-amp);
        const delta=angle-body.rotation.z;
        body.rotation.z+=Math.atan2(Math.sin(delta),Math.cos(delta))*Math.min(1,dt*13);
      }
      stamp=time;
      body.position.set(x,y,z);
      const q=phase%2-1,stride=.27*amp;
      const hip=.086+Math.sqrt(.789**2-(stride*(2*Math.abs(q)-1))**2);
      torso.position.z=hip;
      torso.rotation.y=.035*amp;
      torso.rotation.z=.083*Math.cos(phase*Math.PI)*amp;
      head.rotation.z=-torso.rotation.z*.7;
      for(const [i,{arm,forearm,thigh,shin,foot}] of sides.entries()){
        const gait=(phase+i)%2;
        const swing=gait>1?Math.sin(Math.PI*(gait-1)):0;
        const reach=gait>1?-Math.cos((gait-1)*Math.PI):1-2*gait;
        const dx=stride*reach,dz=hip-.086-.089*swing*amp;
        const bend=Math.acos(Math.min(1,Math.hypot(dx,dz)/.796));
        thigh.position.z=hip;
        thigh.rotation.y=-Math.atan2(dx,dz)-bend;
        shin.rotation.y=2*bend;
        foot.rotation.y=-thigh.rotation.y-shin.rotation.y-.21*reach*swing*amp;
        arm.rotation.y=.14+.36*amp*reach;
        forearm.rotation.y=-.30+.11*amp*reach;
      }
      if(cloth.transparent!==fade){
        cloth.transparent=fade;cloth.opacity=fade?.14:1;cloth.needsUpdate=true;
      }
    }
    return {body,pose};
  }
  function traffic(current=[],previous=[],u=1,time,ray,limit,external){
    while(actors.length>current.length||actors.length&&actors[0].kind!==current[0].kind){
      const {body}=actors.pop();scene.remove(body);
      const materials=new Set();
      body.traverse(m=>{
        if(m.isMesh){m.geometry.dispose();materials.add(m.material)}
      });
      for(const material of materials){material.map?.dispose();material.dispose()}
    }
    for(const [i,b] of current.entries()){
      const human=b.kind==='person';
      if(!actors[i])actors.push({kind:b.kind,...(human?commuter(i):cart(i))});
      const a=previous[i]??b;
      const x=a.x+(b.x-a.x)*u,y=a.y+(b.y-a.y)*u;
      if(human){
        const turn=b.heading-a.heading;
        const angle=a.heading+Math.atan2(Math.sin(turn),Math.cos(turn))*u;
        const box=new T.Box3(new T.Vector3(x-.36,y-.36,b.z-b.hz),new T.Vector3(x+.36,y+.36,b.z+b.hz));
        const hit=external&&ray.intersectBox(box,new T.Vector3());
        const fade=!!hit&&(box.containsPoint(ray.origin)||hit.distanceTo(ray.origin)<limit);
        actors[i].pose(x,y,b.z-b.hz,time,angle,Math.hypot(b.vx,b.vy),fade);
        continue;
      }
      const {body,wheels,lights,arrows,radius}=actors[i];
      body.position.set(x,y,b.z-b.hz);
      body.rotation.z=b.axis==='y'?Math.PI/2:0;
      const bearing=(b.axis==='y'?y:x)/radius;
      for(const wheel of wheels)wheel.rotation.y=bearing;
      for(const arrow of arrows)arrow.rotation.z=b.direction<0?Math.PI:0;
      const stopped=Math.hypot(b.vx,b.vy)<.01;
      for(const {sign,lamp} of lights)
        lamp.material.color.setHex(stopped?0xffb734:sign===b.direction?0x91fff6:0xff5030);
    }
  }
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
  function furniture(road,boxes,surfaces=[],stops=[],rails=null){
    obstacles.length=badges.length=0;
    marks.position.z=surfaces.length?.025:0;
    // The same coordinates and captions drive the map buttons and floor signs.
    for(const {x,y,label} of stops){
      const placard=document.createElement('canvas');placard.width=placard.height=256;
      const g=placard.getContext('2d');
      g.fillStyle='#105568';g.strokeStyle='#b8fff1';g.lineWidth=7;
      g.beginPath();g.arc(128,128,123,0,2*Math.PI);g.fill();g.stroke();
      g.textAlign='center';g.fillStyle='#b8fff1';g.font='bold 135px system-ui';g.fillText(label[0],128,148);
      g.font='600 44px system-ui';g.fillText(label.slice(1).trim(),128,207);
      const map=new T.CanvasTexture(placard);map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
      part(road,new T.PlaneGeometry(1.1,1.1),new T.MeshBasicMaterial({map,alphaTest:.45}),x,y,.003);
      const disc=document.createElement('canvas');disc.width=disc.height=96;
      const ctx=disc.getContext('2d');
      ctx.fillStyle='#105568';ctx.strokeStyle='#b8fff1';ctx.lineWidth=6;
      ctx.beginPath();ctx.arc(48,48,45,0,2*Math.PI);ctx.fill();ctx.stroke();
      ctx.fillStyle='#eefffc';ctx.textAlign='center';ctx.font='bold 58px system-ui';ctx.fillText(label[0],48,69);
      const badgeMat=overlay(0xffffff);
      badgeMat.map=new T.CanvasTexture(disc);badgeMat.map.colorSpace=T.SRGBColorSpace;badgeMat.alphaTest=.45;
      const badge=part(road,new T.PlaneGeometry(1,1),badgeMat,x,y,.004);
      badge.visible=false;badge.renderOrder=6;badges.push(badge);
    }
    const doorAxes=[...new Set(surfaces.map(s=>s.x))].sort((a,b)=>a-b);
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
      if(kind==='hurdle'){
        // Wrap the marking around the long axis without enlarging the bar.
        const bar=trim(w,d,2*hz,z,0xffffff);
        const tile=document.createElement('canvas');tile.width=tile.height=96;
        const c=tile.getContext('2d');
        c.fillStyle='#1e242b';c.fillRect(0,0,96,96);
        c.transform(1,0,.55,1,0,0);
        for(const dx of [-96,0]){
          c.fillStyle='#ff7814';c.fillRect(dx,0,64,96);
          c.fillStyle='#ffdf37';c.fillRect(dx+15,0,34,96);
        }
        const map=new T.CanvasTexture(tile);
        map.wrapS=map.wrapT=T.RepeatWrapping;map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
        const {position,uv,normal}=bar.geometry.attributes;
        for(let i=0;i<position.count;i++){
          const y=position.getY(i),x=position.getX(i),z=position.getZ(i);
          if(Math.abs(normal.getY(i))<.5)uv.setXY(i,y/.18,(normal.getZ(i)*x-normal.getX(i)*z)/.18);
        }
        rails?.push(bar);
        bar.material.map=map;
        bar.castShadow=true;
        continue;
      }
      if(kind==='temporary'){
        crate(trim,w,d,top);
        obstacles.push({pieces,multipart:true,box:new T.Box3(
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
        const number=doorAxes.indexOf(x)+1;
        const label=desk?'服务台   INFO':shop?'便利店   SHOP':number?
          '换乘通道   '+String(number).padStart(2,'0'):'接驳通道  LINK';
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
  function update(path,camera,position,movers,previous,u,time,external,px=0,yaw=0){
    itinerary(path);
    locator.visible=px>.045;
    if(locator.visible){
      locator.position.copy(position);locator.rotation.z=yaw;locator.scale.setScalar(21*px);
    }
    const goal=path?.at(-1);
    for(const badge of badges){
      const p=badge.position;
      badge.visible=px>.06&&(!goal||Math.hypot(p.x-goal.x,p.y-goal.y)>12*px);
      if(badge.visible){badge.scale.setScalar(17*px);badge.quaternion.copy(camera.quaternion)}
    }
    for(const m of marks.children){
      if(m.geometry.type==='PlaneGeometry')m.scale.y=Math.max(1,px*25);
      else if(m.geometry.type==='CircleGeometry')m.visible=px<.12;
      else if(m.geometry.type==='RingGeometry')m.scale.setScalar(Math.max(1,px*31));
    }
    const ray=new T.Ray(camera.position,position.clone().sub(camera.position).normalize());
    const limit=camera.position.distanceTo(position),hit=new T.Vector3();
    traffic(movers,previous,u,time,ray,limit,external);
    if(!path){obstacles.length=0;return}
    for(const {box,pieces,multipart} of obstacles){
      // Cut away foreground furniture if the chase camera is behind a column.
      const fade=box.containsPoint(ray.origin)||
        (ray.intersectBox(box,hit)&&hit.distanceTo(ray.origin)<limit);
      // Omit trim beyond reading distance. Temporary bins need all sections.
      const far=!multipart&&box.distanceToPoint(camera.position)>28;
      for(const m of pieces){
        m.visible=!far||m===pieces[0];
        const mat=m.material;
        if(mat.transparent===!!fade)continue;
        mat.transparent=!!fade;mat.opacity=fade?.13:1;mat.depthWrite=!fade;mat.needsUpdate=true;
      }
    }
  }
  return {furniture,update};
}
