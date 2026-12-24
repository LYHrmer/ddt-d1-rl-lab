// Reduced D1 controller for MuJoCo-WASM. No course, contact forces, or true pose inputs.
const clip=(x,a=-1,b=1)=>Math.max(a,Math.min(x,b));
const gate=x=>clip(x,0,1);
const dot=(w,x)=>w.reduce((s,v,i)=>s+v*x[i],0);
const linear=(w,x)=>w.map(row=>dot(row,x));
const zero=()=>[0,0,0,0,0,0];
const median=a=>a.sort((a,b)=>a-b)[Math.floor(a.length/2)];
const norm=[.10,.24,3.25,.14,.32,1.9];
const shape=[[.045,0,-.165,-.24],[.100,0,-.085,-.145]];
const target=[[[-.10,.2,3.25],[0,-.24,3.25],[.03,-.06,3.25]],
              [[-.10,.2,1.9],[.14,-.32,1.9],[.05,-.10,1.9]]];

class Surface {
  constructor(){
    this.x=0;this.v=0;this.t=0;this.history=new Map();this.faces=[];this.grid=Array(2560).fill(null);
  }
  eat({speed,depth}){
    this.t++;
    this.x+=.01*(speed+this.v);
    this.v=speed;
    if(depth){
      const samples=depth.filter(([x,y,z])=>x>.52&&x<2.6&&Math.abs(y)<.5&&z<-.08&&z>-.95);
      const key=(x,y)=>Math.floor((x+this.x)/.025)*20+Math.floor((y+.5)/.05);
      const cells=new Map();
      for(const [x,y,z] of samples){
        const k=key(x,y);
        if(!cells.has(k))cells.set(k,[]);
        cells.get(k).push(z);
      }
      const common=[];
      for(const [k,z] of cells){
        if(Math.max(...z)-Math.min(...z)>.014){cells.delete(k);continue}
        const v=median(z);
        cells.set(k,v);
        if(this.history.has(k))common.push(this.history.get(k).h-v);
      }
      if(common.length<3)this.history.clear();
      const origin=common.length>=3?median(common):0;
      for(const [k,z] of cells)this.history.set(k,{h:z+origin,t:this.t});
      let ref=0,dist=Infinity;
      for(const [k,s] of this.history){
        const dx=Math.floor(k/20)*.025-this.x;
        if(dx<-.64 || this.t-s.t>300){this.history.delete(k);continue}
        if(Math.abs(dx)<dist){dist=Math.abs(dx);ref=s.h}
      }
      this.grid=Array.from({length:2560},(_,i)=>{
        const hit=this.history.get(i+20*(Math.round(this.x/.025)-24));
        return hit?Math.round((hit.h-ref)*100):null;
      });
      // Group vertical returns; require observed horizontal surfaces on both sides.
      const hits=[];
      for(let i=1;i<samples.length;i++){
        const [x,y,z]=samples[i], [a,b,h]=samples[i-1];
        if(Math.abs(x-a)<.003 && Math.abs(b-y)<.012 && z<h-.002)hits.push(x);
      }
      hits.sort((a,b)=>a-b);
      for(let i=0;i<hits.length;){
        const j=i++;
        while(i<hits.length && hits[i]-hits[j]<.02)i++;
        if(i-j<4)continue;
        const d=median(hits.slice(j,i));
        const band=sign=>samples.filter(([x])=>(x-d)*sign>.016&&(x-d)*sign<.15).map(p=>p[2]);
        const a=band(-1),b=band(1);
        if(Math.min(a.length,b.length)<4 || [a,b].some(z=>Math.max(...z)-Math.min(...z)>.017))continue;
        const rise=median(b)-median(a),pos=d+this.x;
        if(rise<.034 || rise>.12)continue;
        let prev=this.faces.find(e=>Math.abs(e.x-pos)<.06);
        if(prev){
          prev.x+=.65*(pos-prev.x);prev.h+=.5*(rise-prev.h);prev.n++;prev.t=this.t;
        }else this.faces.push({x:pos,h:rise,t:this.t,n:1});
      }
    }
    this.faces=this.faces.filter(e=>e.x-this.x>-.38&&this.t-e.t<300);
    return this.faces.filter(e=>e.n>=2).sort((a,b)=>a.x-b.x);
  }
}

// CEM residuals fitted on WASM rollouts. Reuse the gait network's continuous
// blend, with no route or step index. The height gate uses depth estimates.
const gaitBlend=v=>gate((v-.55)/.05);
const tallRise=h=>gate((h-.072)/.006);
function tallGait(blend){
  const mix=(a,b)=>a+(b-a)*blend;
  return {
    // Trigger shifts in mm, then fractional changes in learned knee gain.
    lead:[mix(-3.802,6.531),mix(16.031,16.425)],
    entry:[mix(-11.473,-1.94),mix(-26.709,-12.995)],
    gain:[mix(.005,.028),mix(-.038,.032)],
    // Hip and knee in radians, wheel compensation in rad/s.
    frontHip:mix(-.029,.06),frontKnee:mix(.032,.017),
    rearHip:mix(.026,-.004),rearKnee:mix(.008,.01),rearDrive:mix(-1.102,-1.065),
    rearCenter:mix(.103,.076)
  };
}

export class Pilot {
  constructor(params){
    this.p=params;this.surface=new Surface();this.last=this.raw=zero();
    this.hist=Array.from({length:3},()=>[0,0,0]);this.fold=this.steer=this.avg=this.error=0;
    this.brake=null;this.rot=0;this.grade=new GradeAssist();
  }
  get grid(){return this.surface.grid}
  plan(e,prev,next,body,speed){
    const p=this.p,v=body[0],h=Math.min(.055,e.h),c=(v-.625)*5;
    const g1=prev?Math.max(0,(.60-e.x+prev.x)/.30):0;
    const g2=next?Math.max(0,(.60-next.x+e.x)/.30):0;
    const obs=[c,(h-.045)*200,g1,g2,clip(body[2]*3),clip(body[3])];
    const delta=linear(p.residual,[...obs,1]).map((x,i)=>gate((v-.60)/.15)*[.06,.075,.045,.09][i]*Math.tanh(x));
    e.trigger=p.weight.map((w,i)=>.16+.08*Math.tanh(dot(w,obs)+p.bias[i]+delta[i]+
      .4*Math.tanh(dot(p.timing[i],[1,c,g1,g2]))));
    e.gain=[1+delta[2],1+delta[3]];
    // Use the learned high-rise head on confirmed optical heights only.
    const u=gate((e.h-.055)/.005);
    if(!u)return;
    let basis=Array.from({length:5},(_,i)=>Math.exp(-.5*((v-(.45+.0875*i))/.061)**2));
    const mass=basis.reduce((a,b)=>a+b);
    basis=basis.map(x=>x/mass).concat(clip((e.h-.065)/.015));
    const a=Array.from({length:8},(_,j)=>u*Math.tanh(basis.reduce((s,w,i)=>s+w*p.continuous[29+i*8+j],0)));
    const z=clip((e.h-.07)/.012,-1.5,2);
    const x=[1,c,clip((prev?.h||0)/.065),clip((next?.h||0)/.065),z,c*z,0,
             g1?clip((g1-1)*10):0,obs[5],clip((v-speed)*6)];
    const damp=1-gate((.07-e.h)/.011)*(.5+.5*Math.tanh(dot(p.balance.slice(0,3),x)));
    const b=Array.from({length:6},(_,j)=>gate((e.h-.055)/.010)*damp*Math.tanh(dot(p.curriculum.slice(10*j,10*j+10),x)));
    for(let i=0;i<2;i++){
      e.trigger[i]=clip(e.trigger[i]+.028*a[i]+[.023,.043][i]*b[i],.08,.255);
      e.gain[i]*=(1+.09*a[2+i])*(1+.24*b[2+i]);
    }
    // The sparse observer lacks the full support-band features. Taper the
    // 20 mm lead correction to zero at the neighbouring 5 and 7 cm rises.
    const shoulder=u*gate((.070-e.h)/.007);
    e.trigger[0]=clip(e.trigger[0]-.020*shoulder,.06,.255);
    // In a slow approach, the old rear lift can finish before the rear
    // axle reaches the edge. Blend toward a shorter optical lead while
    // retaining the learned timing at higher approach speeds.
    const retime=.5*gate((e.h-.052)/.011)*gate((.75-v)/.20);
    e.trigger[1]+=retime*(.18-e.trigger[1]);
    e.drive=[a[4]+b[4],a[6]+b[5]];
    const weight=tallRise(e.h);
    if(weight){
      const {lead,entry,gain}=tallGait(gaitBlend(v));
      const isolated=1-tallRise(prev?.h||0);
      for(let i=0;i<2;i++){
        e.trigger[i]+=weight*(lead[i]+isolated*entry[i])*.001;
        e.gain[i]*=1+weight*gain[i];
      }
    }
  }
  gait(edges,body,base,speed){
    const p=this.p,v=body[0],raw=zero(),x=this.surface.x;
    for(const [i,e] of edges.entries()){
      const d=e.x-x;
      if(d>.62)continue;
      if(!e.trigger){
        this.plan(e,edges[i-1],edges[i+1],body,speed);
        if(this.fusionLead)for(let a=0;a<2;a++)e.trigger[a]=clip(e.trigger[a]+this.fusionLead[a],.07,.30);
        this.recovery?.plan(e,edges[i-1]);
        this.summit?.plan(e,edges[i-1],this.surface.faces);
      }
      const ref=zero();
      for(let a=0;a<2;a++){
        const t=d-[.17,-.205][a]-e.trigger[a];
        const mix=shape[a].map(s=>gate(.5+(s-t)/.025));
        for(let j=0;j<3;j++)for(let k=0;k<3;k++)ref[a*3+k]+=(mix[j]-mix[j+1])*target[a][j][k];
      }
      if(!ref.some(Boolean))continue;
      let a=[...body,base,clip(2*d),25*Math.min(.055,e.h),1,
             ...ref.map((x,i)=>x/norm[i]),...this.raw.map((x,i)=>x/norm[i])];
      for(let k=0;k<3;k++)a=linear(p['w'+k],a).map((s,i)=>k===2?clip(s+p.b2[i]):Math.tanh(s+p['b'+k][i]));
      a[4]*=clip(p.rear_calf_gain+(v-.60)*(v>=.60?p.rear_calf_slope:p.rear_calf_low_slope),.8,1.25);
      for(const j of [0,3])if(!raw[j+2] && ref[j+2]){
        raw[j]=a[j]*ref[j];raw[j+1]=clip(a[j+1]*ref[j+1]*e.gain[j/3],-.4,.4);raw[j+2]=ref[j+2]*a[j+2];
      }
    }
    this.raw=raw;
    const f=raw[1]/.24,r=raw[4]/.32,error=v-speed;
    const [of,or,oe]=this.hist.shift(),[lf,lr]=this.hist.at(-1);
    this.hist.push([f,r,error*3]);
    const u=[1,(v-.65)*5,error*3,oe,body[3]*.6,body[4]*2,f,r,lf,lr,of,or].map(k=>clip(k,-1.5,1.5));
    const out=raw.slice();
    const blend=gaitBlend(v),fast=gate((v-.60)/.15);
    const head=(j,k)=>p.advance[0][j][k]*(1-blend)+p.advance[1][j][k]*(blend-fast)+p.smooth[1][j][k]*fast;
    const feedback=(j,a)=>a.reduce((s,v,k)=>s+v*head(j,k),0);
    for(let i=0;i<2;i++){
      const j=3*i,g=gate(Math.abs(raw[j+2])/norm[j+2]),now=u[6+i],old=u[10+i];
      const features=[u[4],u[5],u[2],gate((now-old)*1.65),gate(2*now),gate(-now),old,u[7-i],u[11-i],u[1]];
      for(let k=0;k<2;k++){
        const adj=[.075,.145,.105,.155][2*i+k]*Math.tanh(dot(p.legs[2*i+k],u));
        const lim=k ? .40 : .25;
        out[j+k]=clip(raw[j+k]+g*(adj+[.085,.135,.10,.19][2*i+k]*clip(feedback(j+k,features))),-lim,lim);
      }
      out[j+2]=0;
    }
    this.avg+=.15*(error-this.avg);
    const change=this.error-error;this.error=error;
    const visible=edges.map(e=>e.x-x).filter(d=>d>=-.38&&d<=.44);
    if(visible.length){
      const near=visible[0],far=visible.at(-1),phase=(d,width)=>gate(1-Math.min(...visible.map(y=>Math.abs(y-d)))/width);
      const drive=[1,(v-.625)*5,error*5,this.avg*7,change*9,body[3]*.6,body[4]*2,Math.max(0,(near-.07)*5),
                   phase(.22,.10),phase(-.14,.10),Math.max(0,-far*5-.2),(base-.689*v-.019)*7].map(y=>clip(y,-1.5,1.5));
      const ph=[.33,.245,.16,.075,-.015,-.09,-.155].map(d=>phase(d,.09));
      for(const i of [0,1]){
        const j=i*3+2;
        out[j]=5*gate(Math.min((.44-near)/.08,(far+.38)/.08))*Math.tanh(dot(p.drive[i],drive));
        out[j]+=2.4*gate(2*Math.max(...ph))*Math.tanh(feedback(j,[clip(body[3]*.5,-1.5,1.5),clip(body[4]*1.7,-1.5,1.5),clip(error*4,-1.5,1.5),...ph]));
        for(const e of edges)if(e.drive)out[j]+=1.5*e.drive[i]*gate(1-Math.abs(x-e.x+(i?-.13:.16))/.18);
        out[j]=clip(out[j],-5,5);
      }
    }
    // A position-based gait can freeze mid-flexion when the front wheel
    // stalls against a tall lip. Use the largest nearby *measured* rise
    // to reserve traction on both axles and scale the front knee impulse.
    // Fade the correction behind the rear axle and at high approach speed.
    let load=0;
    for(const e of edges){
      const envelope=gate(Math.min((.58-e.x+x)/.12,(e.x-x+.32)/.10));
      load=Math.max(load,gate((e.h-.040)/.023)*envelope);
    }
    const momentum=gate((v-.60)/.20)*gate((load-.90)/.10);
    const deficit=gate((.84+.4*(v-.60)-speed)*4);
    const assist=load*4*deficit*(1-.75*momentum);
    for(const j of [2,5])out[j]=clip(out[j]+assist,-5,5);
    out[1]=clip(out[1]*(1+.25*load*(1-.50*momentum)),-.40,.40);
    // Ease front and rear support transfer independently around camera
    // edges. Overlapping detections cannot multiply the pulse amplitude.
    if(edges.some(e=>tallRise(e.h))){
      const g=tallGait(blend);
      let rear=0,front=0;
      for(const e of edges){
        const d=e.x-x,w=tallRise(e.h);
        rear=Math.max(rear,w*(1-Math.abs(d+g.rearCenter)/.103));
        front=Math.max(front,w*(1-Math.abs(d-.27)/.105));
      }
      out[0]=clip(out[0]+front*g.frontHip,-.25,.25);
      out[1]=clip(out[1]+front*g.frontKnee,-.40,.40);
      out[3]=clip(out[3]+rear*g.rearHip,-.25,.25);
      out[4]=clip(out[4]+rear*g.rearKnee,-.40,.40);
      out[5]=clip(out[5]+rear*g.rearDrive,-5,5);
    }
    this.recovery?.drive(edges,x,body,speed,out);
    this.summit?.drive(edges,x,body,speed,out);
    return out;
  }
  act(obs,speed,turn){
    const {body}=obs;
    this.rot+=Math.abs(turn);
    if(this.rot>=6 || speed<0){this.surface=new Surface();this.rot=0}
    const edges=this.surface.eat(obs);
    let base=0;
    if(speed){
      base=.689*speed+.019*Math.sign(speed);this.brake=null;
    }else{
      if(this.brake===null)this.brake=obs.speed;
      this.brake-=clip(this.brake,-.052,.052);base=.69*this.brake;
    }
    if(speed<=0){
      this.avg=this.error=0;this.raw=zero();
      this.hist=Array.from({length:3},()=>[0,0,0]);
      for(const e of edges)delete e.trigger;
    }
    const delta=speed>0?this.gait(edges,body,base,obs.speed):zero();
    this.fold+=clip(Math.min(1,4*Math.abs(turn))-this.fold,-.1,.1);
    this.steer+=clip(turn-this.steer,-.18,.18);
    for(const j of [0,3])delta[j]=clip(delta[j]+(j?-.25:.25)*this.fold,-.25,.25);
    this.last=delta;
    return this.grade.apply(obs,speed,turn,this.surface,{base,delta,steer:this.steer*5});
  }
}

// Estimate grade from within-frame differences so heave cancels. Track the
// supporting cells with integrated velocity after they enter the blind zone.
export class GradeAssist {
  constructor(){
    this.positive=new Map();
    this.negative=new Map();
    this.reset();
  }
  reset(){
    this.mix=this.extend=0;
    this.up=this.down=false;
    this.surface=null;
    this.last=-Infinity;
    this.positive.clear();
    this.negative.clear();
  }
  sustained(cells,votes,s){
    for(const [i,n] of votes)if(n>=2)cells.set(i,s.t);
    const origin=Math.floor(s.x/.025);
    for(const [i,t] of cells)if(i<origin-16||s.t-t>300)cells.delete(i);
    let count=0;
    // Need 10 of 12 consecutive rows and agreement across two or more lanes.
    for(let i=origin-16;i<origin+48;i++){
      count+=Number(cells.has(i))-Number(cells.has(i-12));
      if(count>=10)return true;
    }
    return false;
  }
  scan(points,s){
    const lanes=[new Map(),new Map(),new Map()];
    for(const [x,y,z] of points){
      if(x<.52||x>2.3||Math.abs(y)>.50||z<-1.45||z>-.08)continue;
      const row=Math.floor((s.x+x)/.025), lane=lanes[y<-.085?0:y>.085?2:1];
      const bin=lane.get(row)||[0,0];
      bin[0]+=z;bin[1]++;lane.set(row,bin);
    }
    const positive=new Map(), negative=new Map();
    for(const lane of lanes)for(const [i,[z,n]] of lane){
      const prev=lane.get(i-4);
      if(!prev)continue;
      const grade=(z/n-prev[0]/prev[1])/.10;
      if(Math.abs(grade)<=.33||Math.abs(grade)>=.56)continue;
      const votes=grade>0?positive:negative;
      votes.set(i-2,(votes.get(i-2)||0)+1);
    }
    this.up=this.sustained(this.positive,positive,s);
    this.down=this.sustained(this.negative,negative,s);
    this.last=s.t;
  }
  apply(obs,cmd,turn,s,a){
    if(cmd<=0||turn){this.reset();return a}
    if(s!==this.surface){this.reset();this.surface=s}
    if(obs.depth?.length)this.scan(obs.depth,s);
    if(s.faces.some(e=>e.n>=2&&e.x-s.x>-.38&&e.x-s.x<.72)){
      this.mix=this.extend=0;
      return a;
    }
    const active=(this.up||this.down)&&s.t-this.last<=15;
    this.mix+=clip(Number(active)-this.mix,-.08,.08);
    if(!this.mix){this.extend=0;return a}
    const tilt=gate(-obs.body[3]/3.5);
    const load=gate((tilt-.45)*2),demand=gate((cmd+.40-obs.speed)*3);
    this.extend+=clip(load*demand-this.extend,-.03,.03);
    // Widen the stance for both directions, add extension on the way up.
    const stance=[-.25,-.39*this.extend,0,.25,.40*this.extend,0];
    const approach=Math.min(.81,cmd+.025);
    const downhill=gate(obs.body[3]/3.5);
    const brake=downhill*(.35-.16*(cmd-.6));
    const target=this.down?a.base-brake:approach+(1-approach)*gate((tilt-.02)*6);
    a.base+=this.mix*(target-a.base);
    for(let j=0;j<6;j++)a.delta[j]+=this.mix*(stance[j]-a.delta[j]);
    return a;
  }
}
