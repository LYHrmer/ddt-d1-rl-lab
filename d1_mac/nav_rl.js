// The training topology is map-specific. Do not apply its actions after
// an edit to the obstacles, footprint or surface zones.
export function navLayoutKey({bounds,boxes,surfaces,radius}){
  const {xmin,xmax,ymin,ymax}=bounds;
  return JSON.stringify([xmin,xmax,ymin,ymax,radius,
    boxes.map(b=>[b.x,b.y,b.hx,b.hy]),surfaces.map(s=>[s.kind,s.x,s.y,s.hx,s.hy])]);
}

// A step terminates at the chosen neighbouring node. Both the simulator
// and the two short segments attaching an arbitrary click use this cost.
export function navEdgeCost(space,a,b,method){
  const length=Math.hypot(a.x-b.x,a.y-b.y);
  if(!length)return 0;
  if(method==='qlearn')return length+.05;
  // Midpoint quadrature for the near-wall penalty. Floor exposure is
  // integrated analytically along each segment, including thin thresholds.
  let risk=0;
  const n=Math.ceil(length/.35);
  for(let i=0;i<n;i++){
    const f=(i+.5)/n;
    const p={x:a.x+f*(b.x-a.x),y:a.y+f*(b.y-a.y)};
    risk+=Math.max(0,1.20-space.clearance(p))**2;
  }
  return length*(1+1.8*risk/n)+.05+2.1*space.exposure(a,b);
}

// Attach continuous positions to the roadmap, then roll out the trained
// policy. No online graph search or fallback to a different planner.
export function makeLearnedRouter(space,policies){
  const key=navLayoutKey(space);
  const artifact=policies.find(p=>p.key===key);
  const nodes=artifact?.nodes??[],n=nodes.length,tables=new Map();
  const margin=space.bounds.xmax-space.bounds.xmin>30 ? .30 : .22;
  function anchors(p,method){
    const sorted=nodes.map((v,i)=>({i,d:Math.hypot(v.x-p.x,v.y-p.y)})).sort((a,b)=>a.d-b.d);
    // Prefer extra tracking room. Only relax this for tight endpoints.
    for(const extra of [Math.min(margin,Math.max(0,space.clearance(p)-space.radius-1e-6)),0]){
      const hits=[];
      for(const {i} of sorted){
        if(!space.visible(p,nodes[i],extra))continue;
        hits.push({i,cost:navEdgeCost(space,p,nodes[i],method)});
        if(hits.length===8)break;
      }
      if(hits.length)return hits;
    }
    return [];
  }
  return function route(a,b,method){
    const fail={path:null,expanded:0};
    if(!n||navLayoutKey(space)!==key||!artifact[method])return fail;
    if(!tables.has(method)){
      let bytes;
      try{
        if(Uint8Array.fromBase64)bytes=Uint8Array.fromBase64(artifact[method]);
        else{
          const text=atob(artifact[method]);
          bytes=new Uint8Array(text.length);
          for(let k=0;k<text.length;k++)bytes[k]=text.charCodeAt(k);
        }
      }
      catch{return fail}
      if(bytes.length!==4*n*n)return fail;
      tables.set(method,new DataView(bytes.buffer));
    }
    const table=tables.get(method),starts=anchors(a,method),goals=anchors(b,method);
    let best=Infinity,i,g;
    for(const start of starts)for(const goal of goals){
      const offset=4*(goal.i*n+start.i);
      const score=start.cost+table.getUint16(offset+2,true)/100+goal.cost;
      if(score<best){best=score;i=start.i;g=goal.i}
    }
    if(!Number.isFinite(best))return fail;
    const seen=new Set(),path=[a];
    if(a.x!==nodes[i].x||a.y!==nodes[i].y)path.push(nodes[i]);
    while(i!==g){
      seen.add(i);
      const j=table.getUint16(4*(g*n+i),true);
      if(j>=n||seen.has(j)||!space.visible(nodes[i],nodes[j],margin))return fail;
      path.push(nodes[j]);
      i=j;
    }
    if(b.x!==nodes[g].x||b.y!==nodes[g].y)path.push(b);
    return {path,expanded:seen.size};
  };
}
