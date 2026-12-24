// Inference twin of vector_policy.py. Input units are m/s, m/s and rad/s.
const clip=(x,limit)=>Math.max(-limit,Math.min(limit,x));
export class VectorPolicy {
  constructor(data){
    if(data?.version!=='D1-vector-1')throw Error('Unknown three-axis gait');
    this.w=data.parameters;
    this.reset();
  }
  reset(){
    this.heading=null;
    this.phase=this.level=this.turn=this.direction=this.vx=0;
    this.v=this.y=this.ix=this.iy=this.rate=0;
    this.active=this.swing=false;
  }
  step(vx,vy,omega,forward,lateral,yaw,gyro){
    const w=this.w;
    if(this.heading===null){
      this.heading=yaw;
      if(vy<0||(!vy&&omega<0))this.phase=Math.PI;
    }
    this.turn+=clip(omega-this.turn,.045);
    this.vx+=clip(vx-this.vx,.052);
    this.direction+=clip(vy-this.direction,.018);
    this.heading+=this.turn*.02;
    const angle=this.heading-yaw;
    const err=clip(angle-2*Math.PI*Math.round(angle/(2*Math.PI)),.4);
    this.heading=yaw+err;
    this.v+=.18*(forward-this.v);
    this.y+=.16*(lateral-this.y);
    this.rate+=.15*(gyro-this.rate);
    this.ix=clip(this.ix+.02*(this.vx-this.v),.08);
    this.iy=clip(this.iy+.02*(this.direction-this.y),.09);
    const turn=this.turn+w.yaw_hold*err+w.yaw_damp*(this.turn-this.rate);
    const target=Math.min(1,Math.abs(this.direction)*10+Math.abs(this.turn)*3);
    this.level+=clip(target-this.level,1/12);
    this.active=!!(this.level||this.turn||this.vx||vy||omega);
    if(!this.active){
      this.reset();
      return {base:0,steer:0,legs:null};
    }
    const d=this.direction;
    const effort=clip(d+w.side_gain*(d-this.y)+w.lateral_i*this.iy,.32);
    let f=this.vx+clip(w.forward_gain*(this.vx-this.v)+w.fore_aft_i*this.ix,.15)+this.level*w.wheel_bias;
    if(vx>2.2&&!vy&&!omega)f=Math.min(f,Math.max(vx,this.vx));
    const base=(13.79*f+.40*clip(f*20,1))/20;
    const steer=clip(w.yaw_drive*turn+w.yaw_bias*d,5);
    const legs=[];
    this.swing=false;
    for(let j=0;j<4;j++){
      const side=j%2===0?1:-1,front=j<2?1:-1;
      const a=this.phase+(side<0?Math.PI:0);
      const span=(w.sweep+w.sweep_speed*Math.abs(this.vx))*effort/.18+front*w.yaw_swing*turn;
      const hip=-clip(span,.135)*Math.cos(a+w.phase)*this.level;
      const knee=w.vertical*hip*side-w.lift*Math.max(0,Math.sin(a))**1.5*this.level;
      legs.push(hip,-w.thigh*knee+w.drive_pitch*this.vx*this.level,knee);
      this.swing ||= knee<-.05;
    }
    this.phase=(this.phase+2*Math.PI*w.frequency*.02)%(2*Math.PI);
    return {base,steer,legs};
  }
}
