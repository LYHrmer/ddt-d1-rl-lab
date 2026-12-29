// Native parity with axis_sensor.py. No scene object or simulator handles.
const AXIS_DT = .002, AXIS_TICKS = 131072 / (2*Math.PI);

class AxisReadout {
  constructor(seed) {
    this.seed=(seed>>>0)||1;
  }
  _noise() {
    this.seed=(Math.imul(1664525,this.seed)+1013904223)>>>0;
    return this.seed/2147483648-1;
  }
  measure([accel,gyro,q,rate]) {
    const a=accel.map(v=>Math.floor((v+.02*this._noise())*1000+.5)*.001);
    const g=gyro.map(v=>Math.floor((v+.0008*this._noise())*10000+.5)*.0001);
    return [a,g,q,rate];
  }
}

export class AxisEstimator {
  constructor(seed=1) {
    this.readout=new AxisReadout(seed);
    this.rot=[1,0,0,0,1,0,0,0,1];
    this.gyro=[0,0,0];
    this.velocity=[0,0];
    this.travel=[0,0];
    this.q=Array(16).fill(0);
    this.rate=Array(16).fill(0);
    this.count=0;
  }
  static encoders(data) {
    if(data.length!==38) throw new Error("Axis requires 38 sensor channels");
    const q=[], rate=[];
    for(let i=0;i<16;i++) {
      q.push(Math.floor(data[6+i]*AXIS_TICKS+.5)/AXIS_TICKS);
      rate.push(Math.floor(data[22+i]*1000+.5)*.001);
    }
    return [q,rate];
  }
  static sample(data) {
    // Detach from the WASM buffer. Never retain mutable views.
    const [q,rate]=AxisEstimator.encoders(data);
    return [[data[0],data[1],data[2]],[data[3],data[4],data[5]],q,rate];
  }
  get speed() {
    const x=this.rot[0], y=this.rot[3];
    return (this.velocity[0]*x+this.velocity[1]*y)/Math.max(.25,Math.hypot(x,y));
  }
  push(packet) {
    this.integrate(this.readout.measure(packet));
  }
  integrate([[ax,ay,az],gyro,q,rate]) {
    this.q=q;
    this.rate=rate;
    this.gyro=gyro;
    if(this.count) {
      const [x,y,z]=this.gyro.map(v=>v*AXIS_DT);
      const a=Math.sqrt(x*x+y*y+z*z);
      if(a) {
        const s=Math.sin(a)/a,c=2*(Math.sin(a*.5)/a)**2;
        const inc=[1-c*(y*y+z*z),c*x*y-s*z,c*x*z+s*y,
                   c*x*y+s*z,1-c*(x*x+z*z),c*y*z-s*x,
                   c*x*z-s*y,c*y*z+s*x,1-c*(x*x+y*y)];
        const r=this.rot, next=[];
        for(let k=0;k<9;k+=3) {
          for(let j=0;j<3;j++) {
            next.push(r[k]*inc[j]+r[k+1]*inc[3+j]+r[k+2]*inc[6+j]);
          }
        }
        this.rot=next;
      }
    }
    this.count++;
    const r=this.rot;
    this.velocity[0]+=AXIS_DT*(r[0]*ax+r[1]*ay+r[2]*az);
    this.velocity[1]+=AXIS_DT*(r[3]*ax+r[4]*ay+r[5]*az);
    this.travel[0]+=this.velocity[0]*AXIS_DT;
    this.travel[1]+=this.velocity[1]*AXIS_DT;
  }
}
