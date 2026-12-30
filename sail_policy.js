import {Arc,infer} from './arc_policy.js?v=6c6263857a98';

export function sweep(p,v){
  const bins=[[-.6,.48],[.48,1.12],[1.12,1.56],[1.56,2.03],[2.03,2.62]];
  const out=[0];
  for(const side of [1,-1]){
    const a=[2.65,2.45,...bins.flatMap(()=>[2.45,0])];
    for(let k=0;k<p.length;k+=3){
      const x=p[k]-v.distance,y=side*(p[k+1]-v.lateral);
      if(!(p[k+2]>-.24))continue;
      if(Math.abs(y)<.32&&x>.22&&x<1.58)out[0]=Math.max(out[0],x);
      if(!(y>.40&&y<2.45))continue;
      if(y>.44&&x>.42&&x<2.65){
        a[0]=Math.min(a[0],x);a[1]=Math.min(a[1],y);
      }
      for(let m=0;m<bins.length;m++)if(x>=bins[m][0]&&x<bins[m][1]){
        a[2+2*m]=Math.min(a[2+2*m],y);
        a[3+2*m]=Math.max(a[3+2*m],y);
      }
    }
    out.push(...a);
  }
  return out.map(x=>Math.round(x*1000)/1000);
}

export function plan(net,o,s,prior){
  const gate=Math.max(.86+o[1]/2,s[0]+.66),width=o[2]/2+.63;
  const count=[1,13].filter(j=>[3,5,7,9,11].some(k=>s[j+k]>.90)).length;
  let side=prior;
  if(count===2){
    const bids=[1,13].map((j,i)=>{
      const f=[(s[j]-gate-.6)*1.7,(s[j+1]-width)*2,o[4]*(1-2*i)*9,
        (width-1.3)*3,(o[6]-.6)*3,(gate-1)*3,(o[1]-.08)*4,
        ...[2,4,6,8,10].map(k=>Math.min(1,(s[j+k]-width)*1.6))];
      return net.heads.long.reduce((sum,w)=>sum+infer(w,f),0);
    });
    side=+(bids[1]>bids[0]);
  }
  return {side,gate,slow:!!s[0]||count!==1};
}

export class Sail extends Arc{
  constructor(w,cloud){
    super(w.orbit,w.arc);
    if(w.sail?.version!=='sail-1')throw Error('Invalid Sail policy');
    this.sail=w.sail;
    this.cloud=cloud;
  }
  request(c,v,vy,r,sim,s){
    const n=this.events.length,skill=super.request(c,v,vy,r,sim,s);
    if(this.events.length>n&&skill==='detour'&&this.bypass){
      const e=this.events.at(-1);
      const {side,gate,slow}=plan(this.sail,e.obs,sweep(this.cloud(sim),c.view),+(e.action==='right'));
      e.action=side?'right':'left';
      this.bypass.y=s.position[1]+c.view.lateral+(1-2*side)*(c.view.width/2+.63);
      this.bypass.d=2*(gate-.86);
      if(slow)this.bypass.pace=2;
    }
    return skill;
  }
}
