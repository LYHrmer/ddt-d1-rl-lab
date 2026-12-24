// Same seeded kinematic shuttle tracks as nav_carts.py. No D1 state input.
const modes=['cross','oncoming','pause','traffic'];
export const movingModes=[...modes,'random'];

export function generateMotion(mode,seed){
  if(!Number.isInteger(seed)||seed<0||seed>999999)throw Error('随机种子应为 0 至 999999 的整数');
  if(!movingModes.includes(mode))return null;
  let state=Math.imul(seed+1,2654435761)>>>0;
  const sample=(lo,hi)=>{
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    return lo+(hi-lo)*(state/4294967296);
  };
  if(mode==='random'){
    const word=sample(0,4294967296);
    mode=modes[(word^(word>>>15))&3];
  }
  const tracks=[];
  function add(axis,fixed,start,end,speed,delay=0,pause=0){
    tracks.push({axis,fixed,start,end,speed,delay,pause});
  }
  if(mode==='oncoming'){
    add('x',sample(-.28,.28),sample(4.2,4.54),-1.35,sample(.28,.45));
  }else{
    const side=sample(0,1)>.5?1:-1;
    if(mode==='traffic'){
      add('y',sample(1.95,2.13),side*sample(1.68,2.02),-side*2.54,sample(.62,.76));
      add('y',sample(3.61,3.83),-side*sample(1.8,2.35),side*2.54,sample(.48,.67),sample(.95,1.8));
    }else{
      const x=sample(2.3,3.2),reach=sample(1.72,2.4);
      const speed=Math.min(.76,Math.max(.46,reach/(x/.8+sample(-.34,.54))));
      add('y',x,side*reach,-side*2.54,speed,0,mode==='pause'?sample(1,2):0);
    }
  }
  return {mode,seed,tracks};
}

export function moversAt(motion,t){
  return motion.tracks.map(({axis,fixed,start,end,speed,delay,pause})=>{
    const duration=Math.abs(end-start)/speed+pause,leg=duration+.85;
    const phase=Math.max(0,t-delay)%(2*leg),reverse=phase>=leg;
    const a=reverse?end:start,b=reverse?start:end;
    let direction=b>a?1:-1,pos,v=0;
    const u=reverse?phase-leg:phase,middle=Math.abs(a)/speed;
    if(u>=duration){pos=b;direction*=-1}
    else if(u>=middle&&u<middle+pause){pos=0}
    else{
      pos=a+direction*speed*(u>=middle+pause?u-pause:u);
      v=t>delay?direction*speed:0;
    }
    const horizontal=axis==='x';
    return {kind:'cart',axis,direction,x:horizontal?pos:fixed,y:horizontal?fixed:pos,
            z:.4,hx:.24,hy:.24,hz:.4,vx:horizontal?v:0,vy:horizontal?0:v};
  });
}
