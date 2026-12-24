// Independent deterministic sampling planners for a single static map.
// All distances are in metres. Both planners use the same swept footprint.
export function makeSampling({bounds,free,visible,clearance,radius}){
  const {xmin,xmax,ymin,ymax}=bounds, width=xmax-xmin, height=ymax-ymin;
  const reserve=.22;
  const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
  const xy=({x,y})=>({x,y});
  function generator(seed){
    return ()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32;
  }
  // Preserve exact clicks near an obstacle. Only the edge incident to such
  // an endpoint may use less than the preferred tracking reserve.
  const margin=p=>Math.max(0,Math.min(reserve,clearance(p)-radius-1e-6));

  function rrt(start,goal){
    const random=generator(0xd10b);
    const stride=Math.max(.8,Math.min(2,Math.hypot(width,height)*.035));
    const root=p=>[{p,parent:null,extra:margin(p)}];
    let a=root(start),b=root(goal),expanded=0;
    function grow(tree,point,connect){
      let node,d2=Infinity;
      for(const n of tree){
        const gap=(n.p.x-point.x)**2+(n.p.y-point.y)**2;
        if(gap<d2){node=n;d2=gap}
      }
      let d=Math.sqrt(d2);
      // Each accepted step toward the same sample is the new nearest node.
      // CONNECT keeps extending until it reaches the other tree or is blocked.
      while(d>0){
        const p=d<=stride?point:{x:node.p.x+(point.x-node.p.x)*stride/d,
                                 y:node.p.y+(point.y-node.p.y)*stride/d};
        if(clearance(p)<=radius+reserve||!visible(node.p,p,node.extra))return null;
        node={p,parent:node,extra:reserve};
        tree.push(node);
        expanded++;
        if(!connect||p===point)return node;
        d=distance(node.p,point);
      }
      return node;
    }
    function chain(n){
      const result=[];
      for(;n;n=n.parent)result.push(xy(n.p));
      return result;
    }
    for(let i=0;i<3000;i++){
      const sample={x:xmin+width*random(),y:ymin+height*random()};
      const left=grow(a,sample,false);
      const right=left&&grow(b,left.p,true);
      if(right){
        const path=chain(left).reverse().concat(chain(right).slice(1));
        if(a[0].p!==start)path.reverse();
        return {path,expanded};
      }
      [a,b]=[b,a];
    }
    return {path:null,expanded};
  }

  let roadmap;
  function buildRoadmap(){
    // Stratified PRM, one randomly jittered candidate per square metre.
    // A spatial index bounds the set of candidate neighbours per vertex.
    const random=generator(0x5eedd1);
    const nodes=[],cols=Math.ceil(width),rows=Math.ceil(height),bins=[];
    function near(p,extra){
      const x=Math.floor(p.x-xmin),y=Math.floor(p.y-ymin),edges=[];
      for(let j=Math.max(0,y-3);j<=Math.min(rows-1,y+3);j++){
        for(let i=Math.max(0,x-3);i<=Math.min(cols-1,x+3);i++){
          const other=bins[j*cols+i];
          if(!other)continue;
          const len=distance(p,other.p);
          if(len<=3&&visible(p,other.p,extra))edges.push({to:other.id,len});
        }
      }
      return edges;
    }
    for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
      const p={x:xmin+x+.1+.8*random(),y:ymin+y+.1+.8*random()};
      if(clearance(p)<=radius+reserve)continue;
      const id=nodes.length,edges=near(p,reserve);
      bins[y*cols+x]={p,id};
      nodes.push({p,edges});
      for(const {to,len} of edges)nodes[to].edges.push({to:id,len});
    }
    return {nodes,near};
  }

  function prm(start,goal){
    roadmap??=buildRoadmap();
    const {nodes,near}=roadmap,n=nodes.length;
    // Temporary connectors leave the cached roadmap unchanged between queries.
    const exits=new Map(near(goal,margin(goal)).map(e=>[e.to,e.len]));
    const queue=[],cost=new Float64Array(n+1).fill(Infinity);
    const parent=new Int32Array(n+1).fill(-1);
    let expanded=0;
    function relax(id,from,g){
      if(g>=cost[id])return;
      cost[id]=g;
      parent[id]=from;
      const f=g+(id===n?0:distance(nodes[id].p,goal));
      let lo=0,hi=queue.length;
      while(lo<hi){
        const mid=(lo+hi)>>1;
        if(queue[mid].f>=f)lo=mid+1;
        else hi=mid;
      }
      queue.splice(lo,0,{id,g,f});
    }
    for(const {to,len} of near(start,margin(start)))relax(to,-1,len);
    while(queue.length){
      const {id,g}=queue.pop();
      if(g>cost[id])continue;
      if(id===n){
        const path=[xy(goal)];
        for(let j=parent[n];j>=0;j=parent[j])path.push(xy(nodes[j].p));
        path.push(xy(start));
        return {path:path.reverse(),expanded};
      }
      expanded++;
      if(exits.has(id))relax(n,id,g+exits.get(id));
      for(const {to,len} of nodes[id].edges)relax(to,id,g+len);
    }
    return {path:null,expanded};
  }

  return (method,start,goal)=>{
    if(method!=='rrt'&&method!=='prm')throw new RangeError('Unknown sampling method');
    if(!free(start)||!free(goal))return {path:null,expanded:0};
    if(visible(start,goal,Math.min(margin(start),margin(goal))))
      return {path:[xy(start),xy(goal)],expanded:0};
    return method==='rrt'?rrt(start,goal):prm(start,goal);
  };
}
