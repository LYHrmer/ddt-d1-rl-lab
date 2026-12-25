// Metric map. Keep north (+y) up even as the 3D camera turns.
export const navDestinations={A:{x:16,y:0},B:{x:16.5,y:4.5},C:{x:12,y:-4.8},home:{x:0,y:0}};
export const hubDestinations={
  A:{x:55,y:0},B:{x:51,y:16},C:{x:43,y:-16},D:{x:24,y:8},E:{x:12,y:-9},
  F:{x:14,y:29},G:{x:34,y:-28},H:{x:72,y:2},I:{x:94,y:26},J:{x:91,y:-25},home:{x:0,y:0}
};
// The southern partition in the crossing hall occupies the usual E stop.
export const linkDestinations={...hubDestinations,E:{x:15.5,y:-8}};
export const navTerrainNames={threshold:'门槛',ramp:'缓坡',hump:'减速带',tactile:'盲道',pavers:'拼缝地砖',curb:'路缘过渡',cable:'线缆盖'};
const navLayouts={
  nav:{left:-3,top:7,width:22,height:14,points:navDestinations},
  nav_hub:{left:-6,top:35,width:110,height:70,points:hubDestinations}
};
const navViews=new WeakMap();
function navViewport(canvas,course,bounds){
  let v=navViews.get(canvas);
  const width=bounds&&bounds.xmax-bounds.xmin,height=bounds&&bounds.ymax-bounds.ymin;
  if(!v||course&&v.course!==course||bounds&&(v.layout.width!==width||v.layout.height!==height||
       v.layout.left!==bounds.xmin||v.layout.top!==bounds.ymax)){
    const layout={...(navLayouts[course]||navLayouts.nav)};
    // A recorded map may predate the extension. Respect its physical limits.
    if(bounds)Object.assign(layout,{left:bounds.xmin,top:bounds.ymax,width,height});
    v={...layout,layout,course:course||'nav',scale:1,maxScale:course==='nav_hub'?16:8};
    navViews.set(canvas,v);
  }
  return v;
}
export function navPoint(canvas,event){
  const rect=canvas.getBoundingClientRect(),v=navViewport(canvas);
  const p=event.touches?.[0]||event.changedTouches?.[0]||event;
  return {x:v.left+v.width*(p.clientX-rect.left)/rect.width,y:v.top-v.height*(p.clientY-rect.top)/rect.height};
}

// Map event coordinates are CSS pixels, independent of the backing store's DPR.
// Keep the location under the cursor or the pinch midpoint fixed across zooms.
export function bindNavMap(canvas,{redraw,onSelect}){
  const pointers=new Map();
  let start,drag=false;
  const centre={x:.5,y:.5};
  function change(factor,from=centre,to=from){
    const v=navViewport(canvas),layout=v.layout;
    const x=v.left+v.width*from.x, y=v.top-v.height*from.y;
    v.scale=Math.max(1,Math.min(v.maxScale,v.scale*factor));
    v.width=layout.width/v.scale;v.height=layout.height/v.scale;
    v.left=Math.min(layout.left+layout.width-v.width,Math.max(layout.left,x-v.width*to.x));
    v.top=Math.max(layout.top-layout.height+v.height,Math.min(layout.top,y+v.height*to.y));
    v.hover=null;
    redraw();
  }
  function gesture(events){
    const rect=canvas.getBoundingClientRect();
    const [a,b=a]=events;
    return {x:((a.clientX+b.clientX)/2-rect.left)/rect.width,
            y:((a.clientY+b.clientY)/2-rect.top)/rect.height,
            span:Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)};
  }
  canvas.style.touchAction='none';
  canvas.onwheel=e=>{
    e.preventDefault();
    if(pointers.size)return;
    change(Math.exp(-Math.max(-.55,Math.min(.55,e.deltaY*(e.deltaMode===0?.002:.04)))),gesture([e]));
  };
  canvas.onpointerdown=e=>{
    if(e.button!==0)return;
    if(!pointers.size){start=e;drag=false}
    else drag=true;
    pointers.set(e.pointerId,e);
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove=e=>{
    const v=navViewport(canvas);
    if(!pointers.has(e.pointerId)){
      if(e.pointerType==='mouse'&&!pointers.size){
        const p=v.hover=navPoint(canvas,e);
        const tolerance=3*v.width/canvas.getBoundingClientRect().width;
        const s=v.surfaces?.find(o=>Math.abs(p.x-o.x)<=Math.max(o.hx,tolerance)&&Math.abs(p.y-o.y)<=o.hy);
        canvas.title=navTerrainNames[s?.kind]||'';
        redraw();
      }
      return;
    }
    if(!drag&&Math.hypot(e.clientX-start.clientX,e.clientY-start.clientY)<5)return;
    drag=true;
    const before=gesture(pointers.values());
    pointers.set(e.pointerId,e);
    const after=gesture(pointers.values());
    canvas.style.cursor='grabbing';
    change(before.span>1&&after.span>1?after.span/before.span:1,before,after);
  };
  canvas.onpointerleave=()=>{navViewport(canvas).hover=null;redraw()};
  canvas.onpointercancel=canvas.onlostpointercapture=canvas.onpointerup=e=>{
    if(!pointers.delete(e.pointerId))return;
    if(e.type!=='pointerup')drag=true;
    if(!pointers.size)canvas.style.cursor='';
  };
  // A browser may synthesize a click after a complete drag or pinch.
  canvas.onclick=e=>{if(!drag&&!pointers.size)onSelect(navPoint(canvas,e))};
  function focus(scale,x,y){
    const v=navViewport(canvas);
    change(scale/v.scale,{x:(x-v.left)/v.width,y:(v.top-y)/v.height},centre);
  }
  return {zoom:factor=>change(factor),reset:()=>change(0),focus,
    get scale(){return navViewport(canvas).scale},
    frame:(meters,x,y)=>focus(navViewport(canvas).layout.width/meters,x,y),
    fit:(points,minWidth=0,padding=1.5)=>{
      if(!points.length)return;
      const {layout}=navViewport(canvas);
      const xs=points.map(p=>p.x),ys=points.map(p=>p.y);
      const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
      const width=Math.max(minWidth,x1-x0+2*padding,(y1-y0+2*padding)*layout.width/layout.height);
      focus(layout.width/width,(x0+x1)/2,(y0+y1)/2);
    },
    reveal:({x,y})=>{
      const v=navViewport(canvas);
      if(x<v.left||x>v.left+v.width||y>v.top||y<v.top-v.height)change(0);
    }};
}

function navSurface(c,{x,y,hx,hy,kind},px){
  c.save();c.translate(x,-y);
  c.fillStyle='#815d38';c.fillRect(-hx,-hy,2*hx,2*hy);
  c.strokeStyle='#ffc276';c.lineWidth=.95*px;c.strokeRect(-hx,-hy,2*hx,2*hy);
  c.beginPath();c.rect(-hx,-hy,2*hx,2*hy);c.clip();
  c.beginPath();
  const step=Math.max(.23,4*px);
  if(kind==='tactile'){
    c.fillStyle='#ffcb85';
    for(let i=-hx+step/2;i<hx;i+=step)for(let j=-hy+step/2;j<hy;j+=step){
      c.moveTo(i+step*.18,j);c.arc(i,j,step*.18,0,2*Math.PI);
    }
    c.fill();
  }else if(kind==='pavers'){
    for(let i=-hx+step;i<hx;i+=step){c.moveTo(i,-hy);c.lineTo(i,hy)}
    for(let i=-hy+step;i<hy;i+=step){c.moveTo(-hx,i);c.lineTo(hx,i)}
  }else if(kind==='ramp'||kind==='curb'){
    for(let i=-hx+step;i<hx;i+=step*1.7){
      c.moveTo(i-step/2,-hy);c.lineTo(i+step/2,0);c.lineTo(i-step/2,hy);
    }
  }else{
    for(let i=-hx-2*hy;i<hx;i+=step){c.moveTo(i,hy);c.lineTo(i+2*hy,-hy)}
  }
  c.strokeStyle='#ffcb85';c.lineWidth=.7*px;c.stroke();
  const name=navTerrainNames[kind];
  // Use upright characters even for elongated crosswalks. Leave the
  // centre free for the navigation path through the doorway.
  if(name&&hx>8*px&&hy>23*px){
    const rows=hx>(name.length*6+1)*px?[name]:[...name];
    if(hy>(rows.length*12+10)*px){
      const w=(rows[0].length*11+4)*px,h=(rows.length*12+2)*px;
      c.translate(0,-hy+.64+h/2);
      c.textAlign='center';c.textBaseline='middle';c.font='600 '+11*px+'px system-ui';
      c.fillStyle='#664418';c.fillRect(-w/2,-h/2,w,h);
      c.fillStyle='#fff1c1';
      rows.forEach((row,i)=>c.fillText(row,0,(i-(rows.length-1)/2)*12*px));
    }
  }
  c.restore();
}

// Cache the static floor at the resolution of the current viewport.
function navFloor(canvas,v,boxes,surfaces,radius,px){
  const {width,height}=canvas;
  const key=JSON.stringify([width,height,v.left,v.top,v.scale,px,radius,boxes,
    surfaces.map(s=>[s.kind,s.x,s.y,s.hx,s.hy])]);
  if(v.key===key)return v.floor;
  const floor=v.floor??=document.createElement('canvas');
  if(floor.width!==width)floor.width=width;
  if(floor.height!==height)floor.height=height;
  const c=floor.getContext('2d'),m=v.layout,edge=m.left+m.width;
  c.setTransform(width/v.width,0,0,height/v.height,-v.left*width/v.width,v.top*height/v.height);
  const bottom=m.height-m.top;
  c.fillStyle='#102432';c.fillRect(m.left,-m.top,m.width,m.height);
  const spacing=px>.18?5:px>.09?2:1;
  c.beginPath();
  for(let x=Math.ceil(m.left/spacing)*spacing;x<edge;x+=spacing){c.moveTo(x,-m.top);c.lineTo(x,bottom)}
  for(let y=-Math.floor(m.top/spacing)*spacing;y<bottom;y+=spacing){c.moveTo(m.left,y);c.lineTo(edge,y)}
  c.lineWidth=px*.75;c.strokeStyle='#253d4c';c.stroke();
  for(const s of surfaces)navSurface(c,s,px);

  // The planner measures Euclidean clearance, including at corners.
  c.save();c.beginPath();
  for(const {x,y,hx,hy} of boxes){
    c.roundRect(x-hx-radius,-y-hy-radius,2*(hx+radius),2*(hy+radius),radius);
  }
  c.clip();
  c.fillStyle='#253646';c.fillRect(m.left,-m.top,m.width,m.height);
  c.beginPath();
  for(let x=m.left-m.height;x<edge;x+=Math.max(.15,6*px)){c.moveTo(x,bottom);c.lineTo(x+m.height,-m.top)}
  c.lineWidth=px;c.strokeStyle='#425468';c.stroke();c.restore();

  const fills={wall:'#516c80',divider:'#7190a5',desk:'#435f73',shop:'#615f86',gate:'#4c8593',pillar:'#69859b'};
  for(const {x,y,hx,hy,kind} of boxes){
    c.save();c.translate(x,-y);
    if(kind==='hurdle'){
      const stripe=Math.max(2*hx,3*px);
      c.fillStyle='#ff811e';c.fillRect(-stripe/2,-hy,stripe,2*hy);
      c.fillStyle='#341b0d';
      for(let y0=-hy;y0<hy;y0+=Math.max(.18,6*px)){
        c.fillRect(-stripe/2,y0,stripe,Math.min(hy-y0,Math.max(.06,1.8*px)));
      }
      c.restore();
      continue;
    }
    c.beginPath();c.roundRect(-hx,-hy,hx*2,hy*2,kind==='wall'||kind==='divider'?0:.1);
    c.fillStyle=fills[kind]||'#69859b';
    c.fill();c.lineWidth=.85*px;c.strokeStyle='#a1b7c7';c.stroke();
    if(kind==='desk'||kind==='shop'){
      c.textAlign='center';c.textBaseline='middle';
      const text=kind==='shop'?'商铺':'服务台';
      const large=px<.095&&hx*2>(text.length*10+4)*px;
      c.fillStyle='#eff7ff';c.font='600 '+(large?11:10)*px+'px system-ui';
      if(kind==='desk'||large){
        if(large||hy>4*px)c.fillText(large?text:'i',0,0,2*hx-.12);
      }
      else {
        c.strokeStyle='#dbd5ff';c.lineWidth=px;c.strokeRect(-.49,-.25,.98,.65);
        c.fillStyle=c.strokeStyle;c.fillRect(-.66,-.5,1.32,.28);
      }
    }else if(kind==='gate'){
      c.fillStyle='#203b50';c.fillRect(-hx*.68,-.09,hx*1.36,.18);
    }
    c.restore();
  }
  v.key=key;
  return floor;
}

export function drawNavMap(canvas,{course='nav',bounds,boxes=[],robot,goal,path=[],trace=[],returns=[],rear=[],hover,invalid,radius=.62,surfaces=[],alternatives=[],linkEdges=[],stops}){
  const v=navViewport(canvas,course,bounds);
  v.surfaces=surfaces;
  const {width,height}=canvas.getBoundingClientRect();
  if(!width||!height)return;
  const dpr=Math.min(globalThis.devicePixelRatio||1,3);
  const w=Math.round(width*dpr),h=Math.round(height*dpr);
  if(canvas.width!==w)canvas.width=w;
  if(canvas.height!==h)canvas.height=h;
  const c=canvas.getContext('2d'),px=v.width/width;
  c.save();c.drawImage(navFloor(canvas,v,boxes,surfaces,radius,px),0,0);
  c.setTransform(w/v.width,0,0,h/v.height,-v.left*w/v.width,v.top*h/v.height);
  c.lineCap='round';c.lineJoin='round';
  const dot=Math.min(9.5,Math.max(7,1.9/px))*px;
  function circle({x,y},r,fill,stroke,lw=1.4*px){
    c.beginPath();c.arc(x,-y,r,0,2*Math.PI);
    if(fill){c.fillStyle=fill;c.fill()}
    if(stroke){c.strokeStyle=stroke;c.lineWidth=lw;c.stroke()}
  }
  function route(points,color,alternate=false){
    if(!points||points.length<2)return;
    c.beginPath();c.moveTo(points[0].x,-points[0].y);
    for(let i=1;i<points.length;i++)c.lineTo(points[i].x,-points[i].y);
    if(alternate)c.setLineDash([5*px,5*px]);
    c.strokeStyle='#091520';c.lineWidth=(alternate?3:4.5)*px;c.stroke();
    c.strokeStyle=color;c.lineWidth=(alternate?1.6:2.5)*px;c.stroke();
    if(alternate)c.setLineDash([]);
  }
  for(const a of alternatives)route(a.path,a.color,true);
  route(path,'#62ead0');
  // The highlighted span includes approach and recovery. It is not airtime.
  for(const {entry,exit,action} of linkEdges){
    route([entry,exit],'#ffb54f');
    for(const p of [entry,exit])circle(p,3*px,'#0c1c28','#ffb54f',1.8*px);
    if(Math.hypot(exit.x-entry.x,exit.y-entry.y)<35*px)continue;
    const x=(entry.x+exit.x)/2,y=-(entry.y+exit.y)/2-15*px;
    c.save();c.translate(x,y);c.scale(px,px);
    c.fillStyle='#302517';c.fillRect(-15,-8,30,16);
    c.fillStyle='#ffce86';c.font='600 11px system-ui';c.textAlign='center';c.textBaseline='middle';
    c.fillText(({jump:'跳越',step:'抬腿',roll:'滚过'})[action]||'越障',0,0);
    c.restore();
  }
  route(trace,'#76adff');
  for(const p of returns){
    const fresh=robot.t-p.t<=.15;
    circle(p,(fresh?2.6:1.35)*px,fresh?'#ffad49':'#ef954688',null);
  }

  for(const p of rear)if(robot.t-p.t<=.24)circle(p,2.35*px,'#d8a2ff',null);

  // Use an exact metric scale with a consistent apparent size at every zoom.
  const unit=[.1,.2,.5,1,2,5,10,20].find(n=>n/px>30)||20;
  c.save();c.setTransform(w/width,0,0,h/height,0,0);
  c.fillStyle='#d6e9fa';c.font='500 10px system-ui';c.textAlign='left';
  c.shadowColor='#0a161f';c.shadowBlur=3;
  c.fillText(unit+' m',14+unit/px,height-6);
  c.strokeStyle=c.fillStyle;c.lineWidth=1.25;c.beginPath();
  c.moveTo(9,height-13);c.lineTo(9,height-8);c.lineTo(9+unit/px,height-8);c.lineTo(9+unit/px,height-13);c.stroke();
  c.restore();

  const nearby=({x,y})=>[robot,goal,invalid].some(p=>p&&Math.hypot(x-p.x,y-p.y)<dot*2.2);
  const start=v.points.home;
  if(!nearby(start))circle(start,dot*.49,'#102432','#76adff',2*px);
  c.font='700 '+(1.22*dot)+'px system-ui';c.textAlign='center';c.textBaseline='middle';
  for(const [label,p] of Object.entries(stops??v.points)){
    if(label==='home'||nearby(p))continue;
    circle(p,dot,'#194347','#62ead0');
    c.fillStyle='#b5fff3';c.fillText(label,p.x,-p.y);
  }
  if(goal){
    circle(goal,dot*1.34,'#ffc66c22','#ffc66c',2*px);
    circle(goal,dot*.43,'#ffc66c','#392f25');
  }
  if(robot){
    if(radius>dot*1.3)circle(robot,radius,'#1b69c41a','#76adff80',px);
    circle(robot,dot*1.1,'#1b69c4','#add6ff',1.3*px);
    c.save();c.translate(robot.x,-robot.y);c.rotate(-(robot.yaw||0)*Math.PI/180);c.scale(dot,dot);
    c.beginPath();c.moveTo(.94,0);c.lineTo(-.66,.66);c.lineTo(-.38,0);c.lineTo(-.66,-.66);
    c.closePath();c.fillStyle='#fff';c.fill();c.restore();
  }
  const pointer=hover||v.hover;
  if(pointer)circle(pointer,5*px,null,'#e5f1fa',px);
  if(invalid){
    const {x,y}=invalid,r=dot*.54;
    circle(invalid,dot,'#702e39','#ff9282');
    c.beginPath();c.moveTo(x-r,-y-r);c.lineTo(x+r,-y+r);
    c.moveTo(x-r,-y+r);c.lineTo(x+r,-y-r);c.strokeStyle='#fff';c.lineWidth=2*px;c.stroke();
  }
  c.restore();
}
