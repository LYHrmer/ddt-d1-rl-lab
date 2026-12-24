import {makeSampling} from './nav_sampling.js';

export const navMethods={
  astar:{name:'A*',color:'#ff8963',hint:'结合已走路程和到目标的直线距离搜索。'},
  calm:{name:'舒适 A*',color:'#ffbe72',hint:'按路面类型和穿越长度增加代价，优先选较平缓的通道。'},
  theta:{name:'Theta*',color:'#ba9bff',hint:'允许跨栅格直连可见节点，寻找更自然的行驶方向。'},
  dijkstra:{name:'Dijkstra',color:'#67b6ff',hint:'按累计代价从近到远搜索，和 A* 共用通行代价。'},
  rrt:{name:'RRT-Connect',color:'#ff91b5',hint:'从起点和目标各生长一棵树，直到两棵树连通。'},
  prm:{name:'PRM',color:'#bfd980',hint:'用采样点建立通路网，同一张地图可重复查询。'}
};
export function floorBounds({profile,width}){
  return {xmin:profile[0][0],xmax:profile.at(-1)[0],ymin:-width/2,ymax:width/2};
}
// Static, metric station map. Use a circular footprint so a turn in place
// anywhere along a valid segment also clears the furniture.
export function makePlanner(boxes, bounds={xmin:-3,xmax:19,ymin:-7,ymax:7}, surfaces=[]) {
  const {xmin,xmax,ymin,ymax}=bounds;
  const large=xmax-xmin>30;
  const radius=.62, reserve=large ? .28 : .16, step=large ? .25 : .125, epsilon=1e-9;
  function clearance(p) {
    if(!Number.isFinite(p?.x)||!Number.isFinite(p?.y))return -Infinity;
    const edge=Math.min(p.x-xmin,xmax-p.x,p.y-ymin,ymax-p.y);
    if(edge<=0)return edge;
    let d2=edge*edge;
    for(const b of boxes){
      const dx=Math.max(0,Math.abs(p.x-b.x)-b.hx);
      const dy=Math.max(0,Math.abs(p.y-b.y)-b.hy);
      d2=Math.min(d2,dx*dx+dy*dy);
    }
    return Math.sqrt(d2)-epsilon; // Treat exact contact as blocked despite roundoff.
  }
  const free=p=>clearance(p)>radius;

  // Both endpoints already have clearance > r. The closest interior
  // approach is a box crossing or a projection of one of its corners.
  function clearSegment(a,b,r) {
    r+=epsilon;
    const dx=b.x-a.x, dy=b.y-a.y, len2=dx*dx+dy*dy;
    if(!len2)return true;
    const ax=Math.abs(dx), ay=Math.abs(dy);
    for(const o of boxes){
      const x=o.x-a.x, y=o.y-a.y;
      const gapX=Math.abs(x-.5*dx)-.5*ax-o.hx;
      const gapY=Math.abs(y-.5*dy)-.5*ay-o.hy;
      if(gapX>r||gapY>r)continue;
      const cross=x*dy-y*dx, extent=o.hx*ay+o.hy*ax;
      if(gapX<=0&&gapY<=0&&Math.abs(cross)<=extent)return false;
      if(Math.abs(cross)>extent+r*Math.sqrt(len2))continue;
      for(const u of [x-o.hx,x+o.hx])for(const v of [y-o.hy,y+o.hy]){
        const along=u*dx+v*dy;
        if(along>0&&along<len2&&(u*dy-v*dx)**2<=r*r*len2)return false;
      }
    }
    return true;
  }
  function visible(a,b,margin=0) {
    const r=radius+Math.max(0,margin);
    return clearance(a)>r&&clearance(b)>r&&clearSegment(a,b,r);
  }

  // Keep extra tracking room on long shortcuts. A tight endpoint or
  // passage can relax that preference, never the hard footprint.
  function shortcut(a,b) {
    const r=Math.min(radius+reserve,clearance(a)-1e-6,clearance(b)-1e-6);
    return clearSegment(a,b,Math.max(radius,r));
  }
  const nx=1+Math.floor((xmax-xmin)/step),ny=1+Math.floor((ymax-ymin)/step);
  const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
  const sampling=makeSampling({bounds,free,visible,clearance,radius});
  // Integrate the comfort surcharge over the distance inside each floor zone.
  // Expand the footprint slightly so very thin thresholds are not skipped.
  const roughness={ramp:.2,curb:1.3,tactile:1.6,pavers:1.8,threshold:3.4,hump:3,cable:3.2};
  function exposure(a,b,seen){
    const dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy);
    let extra=0;
    for(const s of surfaces){
      const rx=s.hx+.28,ry=s.hy+.28;
      if(Math.abs((a.x+b.x)/2-s.x)>rx+Math.abs(dx)/2||
         Math.abs((a.y+b.y)/2-s.y)>ry+Math.abs(dy)/2)continue;
      let lo=0,hi=1;
      if(dx){
        const mid=(s.x-a.x)/dx,half=rx/Math.abs(dx);
        lo=Math.max(lo,mid-half);hi=Math.min(hi,mid+half);
      }
      if(dy){
        const mid=(s.y-a.y)/dy,half=ry/Math.abs(dy);
        lo=Math.max(lo,mid-half);hi=Math.min(hi,mid+half);
      }
      if(hi>lo){
        extra+=(hi-lo)*len*(roughness[s.kind]??1);
        seen?.add(s.kind);
      }
    }
    return extra;
  }
  function simplify(points,calm){
    const path=[points[0]];
    const prefix=[0];
    if(calm)for(let i=1;i<points.length;i++)prefix.push(prefix[i-1]+exposure(points[i-1],points[i]));
    for(let i=0;i<points.length-1;){
      let j=points.length-1;
      while(j>i+1&&(!shortcut(points[i],points[j])||
        (calm&&exposure(points[i],points[j])>prefix[j]-prefix[i]+.06)))j--;
      path.push({x:points[j].x,y:points[j].y});
      i=j;
    }
    return path;
  }
  let cells;
  function grid(source,target,method){
    const calm=method==='calm', theta=method==='theta';
    cells??=Array.from({length:nx*ny},(_,i)=>{
      const p={x:xmin+(i%nx)*step,y:ymin+Math.floor(i/nx)*step};
      const d=clearance(p);
      if(d<=radius)return null;
      p.penalty=6*Math.max(0,radius+(large ? .55 : .34)-d)**2;
      p.gap=d-radius;
      return p;
    });
    const cost=new Float64Array(cells.length).fill(Infinity);
    const parent=new Int32Array(cells.length).fill(-1);
    const closed=new Uint8Array(cells.length);
    const queue=[];
    let expanded=0,best=Infinity,end=-1;
    function relax(i,from,g) {
      if(g>=cost[i])return;
      cost[i]=g;
      parent[i]=from;
      const f=g+(method==='dijkstra'?0:distance(cells[i],target));
      let lo=0,hi=queue.length;
      while(lo<hi){
        const mid=(lo+hi)>>1;
        if(queue[mid].f>=f)lo=mid+1;
        else hi=mid;
      }
      queue.splice(lo,0,{i,f});
    }
    const sx=Math.round((source.x-xmin)/step),sy=Math.round((source.y-ymin)/step);
    for(let y=sy-2;y<=sy+2;y++)for(let x=sx-2;x<=sx+2;x++){
      const i=y*nx+x,p=cells[i];
      if(p&&clearSegment(source,p,radius))relax(i,-1,distance(source,p)+(calm?exposure(source,p):0));
    }
    while(queue.length){
      const {i,f}=queue.pop();
      if(f>=best)break;
      if(closed[i])continue;
      closed[i]=1;expanded++;
      const p=cells[i],tail=distance(p,target);
      if(tail<=3*step&&clearSegment(p,target,radius)){
        const g=cost[i]+tail+(calm?exposure(p,target):0);
        if(g<best){best=g;end=i}
        if(!large&&method==='astar')break; // retain the original station's tie handling
      }
      for(let y=-1;y<=1;y++)for(let x=-1;x<=1;x++){
        const j=i+y*nx+x,next=cells[j];
        if(!next||closed[j]||(x&&y&&(!cells[i+x]||!cells[i+y*nx])))continue;
        const len=step*(x&&y?Math.SQRT2:1);
        // The endpoint clearance cones jointly cover short open-floor edges.
        if(p.gap+next.gap<=len&&!clearSegment(p,next,radius))continue;
        const base=cost[i]+len*(1+.5*(p.penalty+next.penalty));
        if(theta&&parent[i]>=0){
          const k=parent[i],u=cells[k],direct=cost[k]+distance(u,next);
          if(direct<cost[j]&&direct<=base+epsilon&&u.gap>reserve&&next.gap>reserve&&
             clearSegment(u,next,radius+reserve)){
            relax(j,k,direct);continue;
          }
        }
        if(base<cost[j])relax(j,i,base+(calm?exposure(p,next):0));
      }
    }
    if(end<0)return {path:visible(source,target)?[source,target]:null,expanded};
    const path=[target];
    for(let k=end;k!==-1;k=parent[k])path.push(cells[k]);
    path.push(source);
    return {path:path.reverse(),expanded};
  }
  function search(start,goal,method='astar'){
    if(!Object.hasOwn(navMethods,method))throw Error('未知路径算法');
    const t=performance.now();
    let path=null,expanded=0,length=0,penalty=0;
    const kinds=new Set();
    if(free(start)&&free(goal)){
      const a={x:start.x,y:start.y},b={x:goal.x,y:goal.y};
      if(shortcut(a,b)&&(method!=='calm'||!exposure(a,b)))path=[a,b];
      else{
        const raw=['rrt','prm'].includes(method)?sampling(method,a,b):grid(a,b,method);
        expanded=raw.expanded;
        if(raw.path)path=simplify(raw.path,method==='calm');
      }
      if(path)for(let i=1;i<path.length;i++){
        length+=distance(path[i-1],path[i]);
        penalty+=exposure(path[i-1],path[i],kinds);
      }
    }
    return {method,path,expanded,length,penalty,kinds:[...kinds],ms:performance.now()-t};
  }
  const plan=(start,goal,method)=>search(start,goal,method).path;
  // Offer a point beyond a real doorway, only when this planner would
  // actually cross the selected treatment on the way to that point.
  function sampleGoal(start,kind,method='astar'){
    const choices=surfaces.filter(s=>s.kind===kind).sort((a,b)=>distance(a,start)-distance(b,start));
    for(const s of choices){
      const side=start.x<s.x?1:-1;
      for(const reach of [1.35,.85]){
        const goal={x:s.x+side*(s.hx+reach),y:s.y};
        if(clearance(goal)<radius+reserve)continue;
        const path=plan(start,goal,method);
        if(path?.some((p,i)=>{
          if(!i||p.x===path[i-1].x)return false;
          const q=path[i-1],t=(s.x-q.x)/(p.x-q.x);
          return t>=0&&t<=1&&Math.abs(q.y+t*(p.y-q.y)-s.y)<s.hy;
        }))return goal;
      }
    }
    return null;
  }
  return {plan,search,free,visible,clearance,radius,bounds,surfaces,exposure,sampleGoal};
}
