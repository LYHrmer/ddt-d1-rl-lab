// Single-exposure D435 measurements in metres, matching jump_vision.py.
// Straight approach to a transverse, flat-topped obstacle on a level floor.
const CX=319.2182922363281,CY=236.77352905273438,F=385.240478515625;
const W=640,H=480;
const columns=[320,300,340,280,360,250,390,215,425];
const median=a=>{
  a.sort((x,y)=>x-y);
  return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2;
};
function rays(n,pixel){
  const xyz=new Float64Array(3*n),length=new Float64Array(n);
  for(let i=0;i<n;i++){
    const [u,v]=pixel(i),y=(CX-u)/F,z=(CY-v)/F;
    xyz.set([1,y,z],3*i);
    length[i]=Math.sqrt(1+y*y+z*z);
  }
  return {xyz,length};
}
const roi=rays(columns.length*H,i=>[columns[Math.floor(i/H)],i%H]);


// Z16 from one exposure and an inertial attitude estimate. No simulator,
// hit IDs or camera poses enter this module. Calibrated 30° downward tilt.
function reproject(depth,spec,rotation,mount,c,s){
  const {xyz,length}=spec;
  if(depth.length!==length.length)throw Error('Incorrect D435 scanline length');
  const points=new Float64Array(xyz.length);
  for(let i=0;i<length.length;i++){
    const k=3*i,u=xyz[k+1],v=xyz[k+2],d=depth[i];
    const x=d*(rotation[0]+rotation[1]*u+rotation[2]*v);
    const y=d*(rotation[3]+rotation[4]*u+rotation[5]*v);
    const z=d*(rotation[6]+rotation[7]*u+rotation[8]*v);
    points[k]=mount[0]+c*x+s*y;
    points[k+1]=mount[1]+c*y-s*x;
    points[k+2]=mount[2]+z;
  }
  return points;
}

function landing(points,floor,back){
  // Observe both wheel lanes across four successive 25 cm ground strips.
  let support=0;
  for(let k=0;k<points.length;k+=3){
    const ahead=points[k]-back,y=points[k+1],h=Math.abs(points[k+2]-floor);
    if(ahead>.012&&ahead<1.5&&Math.abs(y)<.42&&h>.006)return 'blocked';
    if(ahead>=.45&&ahead<1.45&&Math.abs(y)>.11&&Math.abs(y)<.41&&h<.003)
      support|=1<<((y<0?4:0)+Math.floor((ahead-.45)*4));
  }
  return support===255?'clear':'unknown';
}

// No retained state. Call on a settled frame before the front edge leaves
// the image. A clipped width is only a lower bound. No detection is null.
export function detect(readDepth,rot,hud){
  const transverse=true,yaw=Math.atan2(rot[3],rot[0]);
  const rotation=[0,3,6].flatMap(i=>[Math.sqrt(.75)*rot[i]-.5*rot[i+2],
    rot[i+1],.5*rot[i]+Math.sqrt(.75)*rot[i+2]]);
  const c=Math.cos(yaw),s=Math.sin(yaw);
  const [dx,dy,dz]=[0,3,6].map(j=>.4075*rot[j]+.1*rot[j+2]);
  const mount=[c*dx+s*dy,c*dy-s*dx,dz];
  const sample=spec=>reproject(readDepth(spec),spec,rotation,mount,c,s);
  const points=sample(roi),ground=[];
  // Optional sparse frame for the dashboard, detached from the detector.
  if(hud){
    const cloud=[];
    for(let k=0;k<points.length;k+=12)
      if(Number.isFinite(points[k]))cloud.push([points[k],points[k+1],points[k+2]]);
    hud.cloud=cloud;
  }
  for(let i=2;i<points.length;i+=3)if(points[i]>-.60&&points[i]<-.37)ground.push(points[i]);
  if(ground.length<80)return null;
  const floor=median(ground);
  const x=i=>points[3*i],z=i=>points[3*i+2];
  const raised=i=>z(i)>floor+.003&&x(i)>.64&&x(i)<3.65;
  let bottom=H-1;
  while(bottom>=0&&!raised(bottom))bottom--;
  if(bottom<0)return null;
  let top=bottom,peak=z(bottom);
  while(top&&raised(top-1)&&Math.abs(x(top-1)-x(top))<.065)
    peak=Math.max(peak,z(--top));
  if(bottom-top<1||!top||z(bottom)>peak-.002)return null;
  const front=(x(bottom)+x(bottom-1))/2;
  // Intersect the far pixel boundary with the fitted top plane.
  const uv=(CX-320)/F,vv=(CY-top+.5)/F;
  const edge=[0,3,6].map(j=>rotation[j]+rotation[j+1]*uv+rotation[j+2]*vv);
  if(edge[2]>=0)return null;
  const back=mount[0]+(peak-mount[2])*(c*edge[0]+s*edge[1])/edge[2];
  if(!(front<back&&back<front+1))return null;

  const face=[];
  for(let v=top;v<=bottom;v++)if(Math.abs(x(v)-front)<.002)face.push(v);
  if(!face.length)return null;
  const row=face[Math.floor(face.length/2)];
  const line=sample(rays(W,u=>[u,row]));
  // Deskew a transverse face and the landing zone with measured heading.
  const slope=transverse&&Math.abs(c)>.98?s/c:0;
  const same=i=>Math.abs(line[3*i]-slope*line[3*i+1]-front)<.004&&line[3*i+2]>floor+.002;
  if(transverse&&peak-floor<.03){
    for(const offset of [-1,1,-2,2,-3,3]){
      if(row+offset<0||row+offset>=H)continue;
      const more=sample(rays(W,u=>[u,row+offset]));
      for(let i=0;i<W;i++){
        const k=i*3;
        if(!same(i)&&Math.abs(more[k]-slope*more[k+1]-front)<.004&&more[k+2]>floor+.002)
          line.set(more.subarray(k,k+3),k);
      }
    }
  }
  if(slope)for(let i=0;i<points.length;i+=3)points[i]-=slope*points[i+1];
  let left=320,right=320;
  while(left&&same(left-1))left--;
  while(right<W-1&&same(right+1))right++;
  if(right-left<10)return null;
  const high=line[3*left+1],low=line[3*right+1],width=(high-low)*(right-left+1)/(right-left);
  const mm=x=>Math.round(1000*x)/1000||0;
  return {front:mm(front),distance:mm((front+back)/2),height:mm(peak-floor),depth:mm(back-front),
          width:mm(width),lateral:mm((high+low)/2),clipped:left===0||right===W-1,
          landing:landing(points,floor,back)};
}

export {roi};
