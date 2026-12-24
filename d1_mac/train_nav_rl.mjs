// node d1_mac/train_nav_rl.mjs SITE [OUTPUT]
// Train from sampled transitions on a collision-checked waypoint graph.
// No supervised paths, search oracle, test clicks or drive rollouts are inputs.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve} from 'node:path';
import {makeNavSpace} from './nav_space.js';
import {navEdgeCost,navLayoutKey} from './nav_rl.js';

const dir=resolve(process.argv[2]||'.mac-cache/site');
const out=resolve(process.argv[3]||'d1_mac/results/nav');
const {courses}=JSON.parse(readFileSync(resolve(dir,'controller.json')));
const seed=371381;
function generator(seed){
  return ()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32;
}
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);

function topology(space,tiles){
  const {bounds:{xmin,xmax,ymin,ymax},visible,radius,surfaces,clearance}=space;
  const large=xmax-xmin>30;
  const gap=large?2.15:1.28,margin=large?.30:.22;
  const nodes=[];
  function add(x,y,spacing){
    const p={x:+x.toFixed(3),y:+y.toFixed(3)};
    if(clearance(p)<=radius+margin||nodes.some(q=>dist(p,q)<spacing))return;
    nodes.push(p);
  }
  // Uniformly sample free space. Add points near both sides of passages
  // for useful control actions even where a regular lattice misses a door.
  for(const s of surfaces){
    for(const sign of [-1,1])add(s.x+sign*1.26,s.y,gap*.75);
  }
  const random=generator(seed);
  // Keep the original density and deterministic sample sequence in the
  // partitioned core. Wider outer halls admit a coarser graph, limiting
  // the size of the two goal-conditioned tables served to the browser.
  const core=tiles?.[0];
  let dense=0;
  if(core){
    const [cx,cy,hx,hy]=core;
    for(let k=0;k<16000;k++){
      const x=cx-hx+2*hx*random(),y=cy-hy+2*hy*random();
      if(Math.abs(x-cx)<hx-.16-margin-radius&&Math.abs(y-cy)<hy-.16-margin-radius)add(x,y,gap);
    }
    dense=nodes.length;
  }
  for(let k=0;k<(large?16000:4000);k++){
    const x=xmin+(xmax-xmin)*random(),y=ymin+(ymax-ymin)*random();
    if(core&&Math.abs(x-core[0])<core[2]&&Math.abs(y-core[1])<core[3])continue;
    add(x,y,core?3.8:gap);
  }
  const reach=large?8:4.8;
  const edges=nodes.map((p,i)=>nodes.flatMap((q,j)=>
    i!==j&&dist(p,q)<(core&&Math.max(i,j)>=dense?11:reach)&&visible(p,q,margin)?[j]:[]));
  if(edges.some(e=>!e.length))throw Error('Isolated action state');
  // Check connectivity only. The traversal order is never available to training.
  const seen=new Set([0]);
  for(const i of seen)for(const j of edges[i])seen.add(j);
  if(seen.size!==nodes.length)throw Error('Disconnected graph: '+seen.size+'/'+nodes.length);
  return {nodes,edges};
}

function train(space,{nodes,edges},method){
  const random=generator(seed),n=nodes.length,sarsa=method==='sarsa';
  const cost=edges.map((list,i)=>list.map(j=>navEdgeCost(space,nodes[i],nodes[j],method)));
  const alpha=.85,epochs=80,maxSteps=96;
  const log=new Map([0,1,4,12,32,epochs].map(epoch=>[epoch,{epoch,reached:0,decisions:0}]));
  // Store the greedy action (next waypoint index) and the learned return
  // in 1/100 reward units. No Q table or training dependencies at runtime.
  const policy=Buffer.alloc(n*n*4);
  let updates=0,episodes=0,completed=0;
  const order=new Uint16Array(n-1);
  for(let g=0;g<n;g++){
    // Optimistic straight-line estimate. An untrained greedy policy simply
    // aims at the neighbour closest to the goal and can get stuck at walls.
    const gap=nodes.map(p=>dist(p,nodes[g]));
    const q=edges.map((list,i)=>Float64Array.from(list,j=>-gap[i]));
    const best=new Uint16Array(n),value=new Float64Array(n),mean=new Float64Array(n);
    function refresh(i){
      const list=q[i];
      let pick=0,sum=0;
      for(let a=0;a<list.length;a++){
        sum+=list[a];
        if(list[a]>list[pick]||(list[a]===list[pick]&&gap[edges[i][a]]<gap[edges[i][pick]]))pick=a;
      }
      best[i]=pick;value[i]=list[pick];mean[i]=sum/list.length;
    }
    for(let i=0,j=0;i<n;i++)if(i!==g){order[j++]=i;refresh(i)}
    function assess(row){
      const visited=new Int32Array(n);
      for(const start of order){
        let i=start,hops=0;
        while(i!==g&&visited[i]!==start+1){
          visited[i]=start+1;
          i=edges[i][best[i]];hops++;
        }
        if(i===g){row.reached++;row.decisions+=hops}
      }
    }
    assess(log.get(0));
    for(let epoch=1;epoch<=epochs;epoch++){
      const eps=sarsa?.05:.14;
      for(let k=order.length-1;k>0;k--){
        const j=Math.floor(random()*(k+1)),tmp=order[k];
        order[k]=order[j];order[j]=tmp;
      }
      for(const start of order){
        let i=start;
        episodes++;
        for(let step=0;i!==g&&step<maxSteps;step++){
          const a=random()<eps?Math.floor(random()*edges[i].length):best[i];
          const j=edges[i][a],reward=-cost[i][a];
          // Undiscounted episodic return. The terminal values stay zero.
          const next=sarsa?(1-eps)*value[j]+eps*mean[j]:value[j];
          q[i][a]+=alpha*(reward+next-q[i][a]);
          refresh(i);
          updates++;i=j;
        }
        if(i===g)completed++;
      }
      if(log.has(epoch))assess(log.get(epoch));
    }
    for(let i=0;i<n;i++){
      const offset=(g*n+i)*4;
      policy.writeUInt16LE(i===g?g:edges[i][best[i]],offset);
      policy.writeUInt16LE(Math.round(-100*value[i]),offset+2);
    }
  }
  const states=n*(n-1);
  const history=[...log.values()].map(({epoch,reached,decisions})=>({
    epoch,reached,states,meanHops:reached?+(decisions/reached).toFixed(3):null}));
  const metrics={method,alpha,epochs,episodes,completed,updates,maxSteps,history};
  console.log(JSON.stringify(metrics));
  if(history.at(-1).reached!==states)throw Error('Greedy cycle in '+method);
  return {metrics,policy:policy.toString('base64')};
}

const policies=[],report={seed,maps:[]};
for(const id of ['nav','nav_hub']){
  const {boxes,profile,width,surfaces,floorTiles}=courses.find(c=>c.id===id);
  const bounds={xmin:profile[0][0],xmax:profile.at(-1)[0],ymin:-width/2,ymax:width/2};
  const space=makeNavSpace(boxes,bounds,surfaces);
  const graph=topology(space,floorTiles),nodes=graph.nodes.length,actions=graph.edges.reduce((s,e)=>s+e.length,0);
  console.log({id,nodes,actions});
  const artifact={key:navLayoutKey(space),nodes:graph.nodes},results=[];
  for(const method of ['qlearn','sarsa']){
    const {metrics,policy}=train(space,graph,method);
    artifact[method]=policy;
    results.push(metrics);
  }
  policies.push(artifact);
  report.maps.push({id,nodes,actions,results});
}
mkdirSync(out,{recursive:true});
writeFileSync(resolve(out,'rl_policy.js'),'// Generated by train_nav_rl.mjs.\nexport const navPolicies='+JSON.stringify(policies)+';\n');
writeFileSync(resolve(out,'rl_training.json'),JSON.stringify(report,null,2)+'\n');
