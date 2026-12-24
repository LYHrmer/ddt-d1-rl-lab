// Static, metric station map. Use a circular footprint so a turn in place
// anywhere along a valid segment also clears the furniture.
export function makePlanner(boxes, bounds={xmin:-3,xmax:19,ymin:-7,ymax:7}) {
  const {xmin,xmax,ymin,ymax}=bounds;
  const radius=.62, reserve=.16, step=.125, epsilon=1e-9;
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
  function simplify(points) {
    const path=[points[0]];
    for(let i=0;i<points.length-1;){
      let j=points.length-1;
      while(j>i+1&&!shortcut(points[i],points[j]))j--;
      path.push({x:points[j].x,y:points[j].y});
      i=j;
    }
    return path;
  }

  const nx=1+Math.floor((xmax-xmin)/step), ny=1+Math.floor((ymax-ymin)/step);
  const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
  let cells;
  function plan(start,goal) {
    if(!free(start)||!free(goal))return null;
    const source={x:start.x,y:start.y}, target={x:goal.x,y:goal.y};
    if(shortcut(source,target))return [source,target];
    cells??=Array.from({length:nx*ny},(_,i)=>{
      const p={x:xmin+(i%nx)*step,y:ymin+Math.floor(i/nx)*step};
      const d=clearance(p);
      if(d<=radius)return null;
      // Non-negative surcharge keeps the Euclidean A* heuristic admissible.
      p.penalty=6*Math.max(0,radius+.34-d)**2;
      return p;
    });
    const cost=new Float64Array(cells.length).fill(Infinity);
    const parent=new Int32Array(cells.length).fill(-1);
    const closed=new Uint8Array(cells.length);
    const queue=[];
    function relax(i,from,g) {
      if(g>=cost[i])return;
      cost[i]=g;
      parent[i]=from;
      const f=g+distance(cells[i],target);
      let lo=0,hi=queue.length;
      while(lo<hi){
        const mid=(lo+hi)>>1;
        if(queue[mid].f>=f)lo=mid+1;
        else hi=mid;
      }
      queue.splice(lo,0,{i,f});
    }
    // Attach exact clicks to nearby visible cells, never snap across a wall.
    const sx=Math.round((source.x-xmin)/step),sy=Math.round((source.y-ymin)/step);
    for(let y=sy-2;y<=sy+2;y++)for(let x=sx-2;x<=sx+2;x++){
      const i=y*nx+x, p=cells[i];
      if(p&&clearSegment(source,p,radius))relax(i,-1,distance(source,p));
    }
    while(queue.length){
      const {i}=queue.pop();
      if(closed[i])continue;
      closed[i]=1;
      const p=cells[i];
      if(distance(p,target)<=3*step&&clearSegment(p,target,radius)){
        const points=[target];
        for(let k=i;k!==-1;k=parent[k])points.push(cells[k]);
        points.push(source);
        return simplify(points.reverse());
      }
      for(let y=-1;y<=1;y++)for(let x=-1;x<=1;x++){
        const j=i+y*nx+x, next=cells[j];
        if(!next||closed[j])continue;
        if(x&&y&&(!cells[i+x]||!cells[i+y*nx]))continue;
        const g=cost[i]+step*(x&&y?Math.SQRT2:1)*(1+.5*(p.penalty+next.penalty));
        if(g<cost[j]&&clearSegment(p,next,radius))relax(j,i,g);
      }
    }
    return visible(source,target)?[source,target]:null;
  }
  return {plan,free,visible,clearance,radius};
}
