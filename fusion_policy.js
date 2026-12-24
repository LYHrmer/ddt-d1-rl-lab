// CPU policy twin. The input cloud is levelled in the current heading frame.
const clip=(a,b)=>Math.min(b,Math.max(-b,a));
export class Fusion{
  constructor(data){
    if(data?.version!=='D1-fusion-1')throw Error('Mixed driving policy not found');
    this.w=data.parameters;
    this.x=this.y=this.relief=0;
    this.tracks=[];
    this.until=this.align=-Infinity;
    this.ground=false;
  }
  trim(yaw,rate){
    return clip(-this.w.hold*yaw-this.w.damping*rate,2.5);
  }
  observe(points,yaw){
    const c=Math.cos(yaw),s=Math.sin(yaw),w=this.w,tall=[],low=[];
    for(const [dx,dy,h] of points){
      const x=c*dx-s*dy,y=s*dx+c*dy;
      if(x<=.48)continue;
      if(h>-.15&&x<w.preview)tall.push([x,y]);
      if(x<w.lookahead&&Math.abs(y)<.48&&h<-.17)low.push(h);
    }
    if(tall.length>=5){
      const near=Math.min(...tall.map(p=>p[0]));
      const face=tall.filter(p=>p[0]<near+.05).map(p=>p[1]);
      // Reject accumulated staircase rise. Look for a vertical face
      // within a single distance slice, including its lower returns.
      const wall=points.filter(([dx,dy])=>Math.abs(c*dx-s*dy-near)<.05).map(p=>p[2]);
      if(face.length>=5&&Math.max(...wall)-Math.min(...wall)>.13){
        const front=this.x+near,centre=this.y+(Math.min(...face)+Math.max(...face))/2;
        if(!this.tracks.some(p=>Math.abs(p[0]-front)<.55)){
          this.tracks.push([front,centre>=0?-1:1]);
          this.tracks.sort((a,b)=>a[0]-b[0]);
        }
      }
    }
    if(low.length>=12){
      low.sort((a,b)=>a-b);
      this.relief=low[Math.floor(.95*low.length)]-low[Math.floor(.10*low.length)];
      if(this.relief>w.relief)this.until=Math.max(this.until,this.x+2);
    }
  }
  step({depth,yaw,ax,ay},speed){
    this.x+=ax*.02;this.y+=ay*.02;
    if(depth)this.observe(depth,yaw);
    const w=this.w;
    while(this.tracks.length&&this.tracks[0][0]+w.release<=this.x){
      this.tracks.shift();this.align=this.x+3;
    }
    const detected=!!this.tracks.length;
    let stage='cruise',vx=speed,turn=0,vy=0;
    if(speed<=0)stage='idle';
    else if(detected||(this.x<this.align&&!this.ground)){
      stage=detected?'avoid':'align';
      const err=(detected?this.tracks[0][1]*w.offset:0)-this.y;
      const heading=clip(w.turn_gain*err*(detected?1:Math.min(1,Math.abs(err)*1.3)),w.heading);
      turn=clip((heading-yaw)*w.yaw_gain,.45);
      if(detected){
        const d=this.tracks[0][0]-this.x;
        vx=Math.min(speed,w.pass_speed);
        if(d>.12&&Math.abs(err)>.14)
          vx=Math.min(vx,Math.max(.25,(d-.26)*w.approach/Math.abs(err)));
        if(d>w.blend)vx=Math.min(speed,vx+(d-w.blend)*.48);
      }else vx=Math.min(speed,w.recover);
      vy=clip(clip(w.side_gain*err,w.sweep+.055)-vx*Math.sin(yaw),w.sweep);
      if(Math.abs(vy)<.045)vy=0;
      if(Math.abs(turn)<.04)turn=0;
      if(!detected&&Math.abs(yaw)<.018&&Math.abs(err)<.12){
        this.align=-Infinity;turn=vy=0;stage='cruise';
      }
    }
    if(speed>0&&stage==='cruise'&&this.x<this.until){
      stage='terrain';vx=Math.min(speed,w.tread_speed);
    }
    if(speed>0)this.ground=stage==='terrain';
    return {vx,vy,yaw_rate:turn,detected,terrain:this.ground,stage};
  }
}
