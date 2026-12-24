// Depth-only slalom planner. Pose is short-term odometry from integrated IMU velocity.
const clip=(x,limit)=>Math.max(-limit,Math.min(limit,x));
export class Obstacle{
  constructor(){
    this.x=this.y=0;
    this.tracks=[];
  }
  step({depth,yaw,ax,ay},speed){
    this.x+=ax*.02;
    this.y+=ay*.02;
    if(depth){
      const c=Math.cos(yaw),s=Math.sin(yaw);
      const points=[];
      for(const [x,y,h] of depth){
        const forward=c*x-s*y;
        if(forward>.48 && forward<3.25 && h>-.19)points.push([forward,s*x+c*y]);
      }
      if(points.length>=5){
        const near=Math.min(...points.map(p=>p[0]));
        const ys=points.filter(p=>p[0]<near+.045).map(p=>p[1]);
        if(ys.length>=5){
          const front=this.x+near,centre=this.y+(Math.max(...ys)+Math.min(...ys))/2;
          if(!this.tracks.some(t=>Math.abs(t[0]-front)<.5)){
            this.tracks.push([front,centre>=0?-1:1]);
            this.tracks.sort((a,b)=>a[0]-b[0]);
          }
        }
      }
    }
    this.tracks=this.tracks.filter(t=>t[0]+.84>this.x);
    const detected=!!this.tracks.length;
    if(speed<=0)return {vx:0,vy:0,yaw_rate:0,detected};
    const target=detected?this.tracks[0][1]*.675:0;
    const error=target-this.y;
    const heading=clip(.60*error,.23);
    const turn=clip((heading-yaw)*2,.35);
    let forward=Math.min(speed,.48);
    if(detected){
      const distance=this.tracks[0][0]-this.x;
      if(distance>.12 && Math.abs(error)>.13){
        forward=Math.min(forward,Math.max(.14,(distance-.31)*.195/Math.abs(error)));
      }
    }
    const lateral=clip(.92*error,.235)-forward*Math.sin(yaw);
    return {vx:forward,vy:Math.abs(lateral)>=.08?clip(lateral,.18):0,
            yaw_rate:Math.abs(turn)>=.05?turn:0,detected};
  }
}
