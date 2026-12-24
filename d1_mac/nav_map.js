// The station is 22 × 14 metres. Keep north (+y) up even as the 3D camera turns.
export const navDestinations={A:{x:16,y:0},B:{x:16.5,y:4.5},C:{x:12,y:-4.8},home:{x:0,y:0}};
export function navPoint(canvas,event){
  const rect=canvas.getBoundingClientRect();
  const p=event.touches?.[0]||event.changedTouches?.[0]||event;
  return {x:22*(p.clientX-rect.left)/rect.width-3,y:7-14*(p.clientY-rect.top)/rect.height};
}

// Cache the static floor separately so a live pose update only draws the overlays.
const navFloors=new WeakMap();
function navFloor(canvas,boxes,radius){
  const {width,height}=canvas;
  const key=JSON.stringify([width,height,radius,boxes]);
  const old=navFloors.get(canvas);
  if(old?.key===key)return old.floor;
  const floor=document.createElement('canvas');
  floor.width=width;floor.height=height;
  const c=floor.getContext('2d');
  c.setTransform(width/22,0,0,height/14,3*width/22,height/2);
  c.fillStyle='#102432';c.fillRect(-3,-7,22,14);
  c.beginPath();
  for(let x=-2;x<19;x++){c.moveTo(x,-7);c.lineTo(x,7)}
  for(let y=-6;y<7;y++){c.moveTo(-3,y);c.lineTo(19,y)}
  c.lineWidth=.036;c.strokeStyle='#253d4c';c.stroke();

  // The planner measures Euclidean clearance, including at corners.
  c.save();c.beginPath();
  for(const {x,y,hx,hy} of boxes){
    c.roundRect(x-hx-radius,-y-hy-radius,2*(hx+radius),2*(hy+radius),radius);
  }
  c.clip();
  c.fillStyle='#253646';c.fillRect(-3,-7,22,14);
  c.beginPath();
  for(let x=-17;x<19;x+=.4){c.moveTo(x,7);c.lineTo(x+14,-7)}
  c.lineWidth=.06;c.strokeStyle='#384b5d';c.stroke();c.restore();

  for(const {x,y,hx,hy,kind} of boxes){
    c.save();c.translate(x,-y);
    c.beginPath();c.roundRect(-hx,-hy,hx*2,hy*2,kind==='wall'?0:.1);
    c.fillStyle=kind==='wall'?'#516c80':kind==='desk'?'#435f73':'#69859b';
    c.fill();c.lineWidth=.045;c.strokeStyle='#a1b7c7';c.stroke();
    if(kind==='desk'){
      c.textAlign='center';c.textBaseline='middle';
      c.fillStyle='#eff7ff';c.font='600 .6px system-ui';c.fillText('服务台',0,0,2*hx-.2);
    }else if(kind==='gate'){
      c.fillStyle='#203b50';c.fillRect(-hx*.68,-.09,hx*1.36,.18);
    }
    c.restore();
  }
  c.fillStyle='#91aabe';c.font='500 .52px system-ui';c.fillText('2 m',-1.45,5.55);
  c.strokeStyle=c.fillStyle;c.lineWidth=.065;c.beginPath();
  c.moveTo(-2,5.60);c.lineTo(-2,5.84);c.lineTo(0,5.84);c.lineTo(0,5.60);c.stroke();
  navFloors.set(canvas,{key,floor});
  return floor;
}

export function drawNavMap(canvas,{boxes=[],robot,goal,path=[],trace=[],hover,invalid,radius=.62}){
  const {width,height}=canvas.getBoundingClientRect();
  if(!width||!height)return;
  const dpr=Math.min(globalThis.devicePixelRatio||1,3);
  const w=Math.round(width*dpr),h=Math.round(height*dpr);
  if(canvas.width!==w)canvas.width=w;
  if(canvas.height!==h)canvas.height=h;
  const c=canvas.getContext('2d');
  c.save();c.drawImage(navFloor(canvas,boxes,radius),0,0);
  c.setTransform(w/22,0,0,h/14,3*w/22,h/2);
  c.lineCap='round';c.lineJoin='round';
  const dot=Math.max(.42,Math.min(.65,9*22/width));
  function circle({x,y},r,fill,stroke,lw=.07){
    c.beginPath();c.arc(x,-y,r,0,2*Math.PI);
    if(fill){c.fillStyle=fill;c.fill()}
    if(stroke){c.strokeStyle=stroke;c.lineWidth=lw;c.stroke()}
  }
  function route(points,color){
    if(!points||points.length<2)return;
    c.beginPath();c.moveTo(points[0].x,-points[0].y);
    for(let i=1;i<points.length;i++)c.lineTo(points[i].x,-points[i].y);
    c.strokeStyle='#091520';c.lineWidth=.24;c.stroke();
    c.strokeStyle=color;c.lineWidth=.14;c.stroke();
  }
  route(path,'#62ead0');route(trace,'#76adff');
  const nearby=({x,y})=>[robot,goal,invalid].some(p=>p&&Math.hypot(x-p.x,y-p.y)<dot*2.2);
  const start=navDestinations.home;
  if(!nearby(start))circle(start,.22,'#102432','#76adff',.10);
  c.font='700 '+(1.22*dot)+'px system-ui';c.textAlign='center';c.textBaseline='middle';
  for(const [label,{x,y}] of Object.entries(navDestinations)){
    if(label==='home')continue;
    if(nearby({x,y}))continue;
    circle({x,y},dot,'#194347','#62ead0');
    c.fillStyle='#b5fff3';c.fillText(label,x,-y+.025);
  }
  if(goal){
    circle(goal,dot*1.27,'#ffc66c22','#ffc66c',.105);
    circle(goal,.2,'#ffc66c','#392f25');
  }
  if(robot){
    circle(robot,dot*1.1,'#1b69c4','#add6ff',.06);
    c.save();c.translate(robot.x,-robot.y);c.rotate(-(robot.yaw||0)*Math.PI/180);c.scale(dot,dot);
    c.beginPath();c.moveTo(.94,0);c.lineTo(-.66,.66);c.lineTo(-.38,0);c.lineTo(-.66,-.66);
    c.closePath();c.fillStyle='#fff';c.fill();c.restore();
  }
  if(hover)circle(hover,.25,null,'#e5f1fa',.06);
  if(invalid){
    const {x,y}=invalid,r=.27;
    circle(invalid,.47,'#702e39','#ff9282');
    c.beginPath();c.moveTo(x-r,-y-r);c.lineTo(x+r,-y+r);
    c.moveTo(x-r,-y+r);c.lineTo(x+r,-y-r);c.strokeStyle='#fff';c.lineWidth=.11;c.stroke();
  }
  c.restore();
}
