// Keel IMU, calibrated Z16 and wheel-constraint estimator. No physics handle.
import {AxisEstimator} from './axis_sensor.js?v=e4db45e6615e';

const dt=.002;
const rays=[];
for(const [j,u] of [320,300,340,280,360,250,390,215,425].entries()){
  for(let v=145;v<465;v+=5){
    const y=(319.2182922363281-u)/385.240478515625;
    const z=(236.77352905273438-v)/385.240478515625;
    rays.push([j*480+v,Math.sqrt(.75)+.5*z,y,-.5+Math.sqrt(.75)*z]);
  }
}

function plane(depth,R){
  const good=[],layers=[];
  for(const [idx,dx,dy,dz] of rays){
    const d=depth[idx],a=dx*d+.4075,b=dy*d,c=dz*d+.1;
    const x=R[0]*a+R[1]*b+R[2]*c,z=R[6]*a+R[7]*b+R[8]*c;
    if(z>-.62&&z<-.34&&x>.55&&x<2.6){
      good.push([x,R[3]*a+R[4]*b+R[5]*c,z]);
      layers.push(z);
    }
  }
  if(good.length<145)return null;
  layers.sort((a,b)=>a-b);
  const mid=(layers[Math.floor(layers.length/2)]+layers[Math.floor((layers.length-1)/2)])/2;
  let points=good.filter(p=>Math.abs(p[2]-mid)<.004);
  let u,v;
  for(const radius of [.00085,.00075]){
    const n=points.length;
    if(n<130||n<good.length*.53)return null;
    let cx=0,cy=0,cz=0,xx=0,yy=0,xy=0,xz=0,yz=0;
    for(const [x,y,z] of points){cx+=x;cy+=y;cz+=z}
    cx/=n;cy/=n;cz/=n;
    for(const [x,y,z] of points){
      const a=x-cx,b=y-cy,c=z-cz;
      xx+=a*a;yy+=b*b;xy+=a*b;xz+=a*c;yz+=b*c;
    }
    const det=xx*yy-xy*xy;
    if(det<.00022*n*n)return null;
    u=(xz*yy-yz*xy)/det;
    v=(yz*xx-xz*xy)/det;
    points=good.filter(([x,y,z])=>Math.abs(z-cz-(x-cx)*u-(y-cy)*v)<radius);
  }
  if(points.length<.53*good.length||Math.abs(u)>.006||Math.abs(v)>.006)return null;
  return [-v,u,0];
}

function exp([x,y,z]){
  const a=Math.sqrt(x*x+y*y+z*z);
  if(!a)return [1,0,0,0,1,0,0,0,1];
  const s=Math.sin(a)/a,c=2*(Math.sin(a*.5)/a)**2;
  return [1-c*(y*y+z*z),c*x*y-s*z,c*x*z+s*y,
          c*x*y+s*z,1-c*(x*x+z*z),c*y*z-s*x,
          c*x*z-s*y,c*y*z+s*x,1-c*(x*x+y*y)];
}

function product(A,B){
  const next=[];
  for(let i=0;i<9;i+=3){
    for(let j=0;j<3;j++)next.push(A[i]*B[j]+A[i+1]*B[3+j]+A[i+2]*B[6+j]);
  }
  return next;
}

export class KeelEstimator extends AxisEstimator {
  constructor(seed=1){
    super(seed);
    this.bias=[0,0,0];
    this.fixes=this.rolls=this.lastFix=this.previousSpeed=this.idleCount=0;
  }
  integrate([a,g,q,v]){
    if(Math.abs(g[2])<.004&&[3,7,11,15].every(i=>Math.abs(v[i])<.17)&&Math.abs(g[0])<.01){
      this.idleCount++;
      this.bias[2]+=(g[2]-this.bias[2])/Math.min(100,this.idleCount);
    }
    super.integrate([a,g.map((z,i)=>z-this.bias[i]),q,v]);
    if(this.count%10)return;
    const speed=this.speed,acceleration=Math.abs(speed-this.previousSpeed);
    this.previousSpeed=speed;
    if(acceleration>.008||this.gyro.some(x=>Math.abs(x)>.045))return;
    const w=[];
    for(let k=0;k<16;k+=4){
      if(Math.max(Math.abs(v[k]),Math.abs(v[k+1]),Math.abs(v[k+2]))>.034)return;
      const lower=.087+.25*Math.cos(q[k+1]+q[k+2]),height=lower+.25*Math.cos(q[k+1]);
      w.push(.087*v[k+3]+height*(v[k+1]+this.gyro[1])+lower*v[k+2]);
    }
    if(Math.max(...w)-Math.min(...w)>.09)return;
    const delta=w.reduce((a,b)=>a+b,0)/4-speed;
    if(Math.abs(delta)>.115)return;
    const x=this.rot[0],y=this.rot[3],lateral=x*this.velocity[1]-y*this.velocity[0];
    if(Math.abs(lateral)>.08)return;
    this.velocity[0]+=.067*delta*x+.035*lateral*y;
    this.velocity[1]+=.067*delta*y-.035*lateral*x;
    this.rolls++;
  }
  correctDepth(depth){
    if(this.gyro.some(x=>Math.abs(x)>.5))return depth;
    const r=this.rot;
    const d=plane(depth,product(r,exp(this.gyro.map(g=>g*dt))));
    if(!d)return depth;
    const elapsed=Math.max(.060,(this.count-this.lastFix)*dt);
    this.lastFix=this.count;
    this.fixes++;
    for(let i=0;i<2;i++){
      const b=r[i]*d[0]+r[3+i]*d[1];
      this.bias[i]=Math.max(-.008,Math.min(.008,this.bias[i]-.092*b/elapsed));
    }
    this.rot=product(exp(d.map(x=>.56*x)),r);
    return depth;
  }
}
