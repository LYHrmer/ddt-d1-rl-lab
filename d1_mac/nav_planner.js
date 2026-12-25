import {makeNavSpace} from './nav_space.js';
import {makeSampling} from './nav_sampling.js';
import {makeLearnedRouter} from './nav_rl.js';
import {navPolicies} from './results/nav/rl_policy.js';

export const navMethods={
  astar:{name:'A*',color:'#ff8963',hint:'结合已走路程和到目标的直线距离搜索。'},
  calm:{name:'舒适 A*',color:'#ffbe72',hint:'按路面类型和穿越长度增加代价，优先选较平缓的通道。'},
  theta:{name:'Theta*',color:'#ba9bff',hint:'允许跨栅格直连可见节点，寻找更自然的行驶方向。'},
  dijkstra:{name:'Dijkstra',color:'#67b6ff',hint:'按累计代价从近到远搜索，和 A* 共用通行代价。'},
  rrt:{name:'RRT-Connect',color:'#ff91b5',hint:'从起点和目标各生长一棵树，直到两棵树连通。'},
  prm:{name:'PRM',color:'#bfd980',hint:'用采样点建立通路网，同一张地图可重复查询。'},
  qlearn:{name:'Q-learning',color:'#ffe071',hint:'根据目标选择下一个路点，优先缩短行程、减少绕路。'},
  sarsa:{name:'Expected SARSA',color:'#f4a5f5',hint:'学习兼顾路程、颠簸和障碍间距的路线，倾向于留出行驶余量。'}
};
export function floorBounds({profile,width}){
  return {xmin:profile[0][0],xmax:profile.at(-1)[0],ymin:-width/2,ymax:width/2};
}
// Static, metric station map. Use a circular footprint so a turn in place
// anywhere along a valid segment also clears the furniture.
export function makePlanner(boxes, bounds={xmin:-3,xmax:19,ymin:-7,ymax:7}, surfaces=[]) {
  const {xmin,xmax,ymin,ymax}=bounds;
  const large=xmax-xmin>30;
  const reserve=large ? .28 : .16, step=large ? .25 : .125, epsilon=1e-9;
  const space=makeNavSpace(boxes,bounds,surfaces);
  // Only an explicitly surveyed rail can be crossed. The ordinary search,
  // including preview and replanning, still treats it as solid.
  const rail=boxes.find(b=>b.kind==='hurdle');
  function jumpLane(a,b){
    if(!rail||!(rail.hz>0&&rail.hz<=.025&&rail.z===rail.hz&&rail.hx>0&&rail.hx<=.020&&
       rail.hy>=.65&&Math.abs(a.y-rail.y)<.025&&Math.abs(b.y-rail.y)<.025&&
       rail.x-a.x>=2.3&&b.x-rail.x>=2.1))return false;
    const lane=makeNavSpace(boxes.filter(o=>o!==rail),bounds,surfaces);
    return lane.clearSegment(a,b,.85)&&lane.exposure(a,b)===0;
  }
  const {radius,free,clearance,visible,clearSegment,exposure}=space;
  // Keep extra tracking room on long shortcuts. A tight endpoint or
  // passage can relax that preference, never the hard footprint.
  function shortcut(a,b) {
    const r=Math.min(radius+reserve,clearance(a)-1e-6,clearance(b)-1e-6);
    return clearSegment(a,b,Math.max(radius,r));
  }
  const nx=1+Math.floor((xmax-xmin)/step),ny=1+Math.floor((ymax-ymin)/step);
  const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
  const sampling=makeSampling({bounds,free,visible,clearance,radius});
  const learned=makeLearnedRouter(space,navPolicies);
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
    // The extra rail changes the layout key of the trained graph.
    if(rail&&(method==='qlearn'||method==='sarsa'))method='astar';
    const usePolicy=method==='qlearn'||method==='sarsa',calm=method==='calm'||method==='sarsa';
    if(free(start)&&free(goal)){
      const a={x:start.x,y:start.y},b={x:goal.x,y:goal.y};
      if(shortcut(a,b)&&(!calm||!exposure(a,b)))path=[a,b];
      else{
        const raw=usePolicy?learned(a,b,method):
          ['rrt','prm'].includes(method)?sampling(method,a,b):grid(a,b,method);
        expanded=raw.expanded;
        if(raw.path)path=simplify(raw.path,calm);
      }
      if(path)for(let i=1;i<path.length;i++){
        length+=distance(path[i-1],path[i]);
        penalty+=exposure(path[i-1],path[i],kinds);
      }
    }
    return {method,path,expanded,learnedSteps:usePolicy?expanded:undefined,
      length,penalty,kinds:[...kinds],ms:performance.now()-t};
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
  return {plan,search,free,visible,clearance,radius,bounds,boxes,surfaces,exposure,sampleGoal,jumpLane};
}
