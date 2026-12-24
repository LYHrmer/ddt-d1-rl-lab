// Shared by the planners and the learning environment, in metres.
export function makeNavSpace(boxes,bounds,surfaces=[]) {
  const {xmin,xmax,ymin,ymax}=bounds;
  const radius=.62, epsilon=1e-9;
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
  return {bounds,boxes,surfaces,free,visible,clearance,radius,clearSegment,exposure};
}
