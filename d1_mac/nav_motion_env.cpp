// Moving obstacle curriculum. Positions and velocities are private to the
// training world. The policy receives depth observations and odometry only.
#include "nav_ppo_plant.hpp"
namespace {
constexpr int N=6+beams+5*13;
struct Cart:Box{
  double x0,y0,vx,vy,delay,pauseAt,wait;
  void place(double X,double Y,double Vx,double Vy,double start,double pause,double hold){
    set(X,Y,uniform(-.12,.12));
    w=uniform(.19,.29);h=uniform(.19,.29);
    x0=X;y0=Y;vx=Vx;vy=Vy;delay=start;pauseAt=pause;wait=hold;
  }
  void update(double time){
    double dt=max(0.,time-delay);
    dt-=std::clamp(dt-pauseAt,0.,wait);
    x=std::clamp(x0+vx*dt,-1.6,6.);
    y=std::clamp(y0+vy*dt,-2.6,2.6);
  }
};
struct Sim{
  std::array<Cart,2> carts;
  std::vector<Point> memory;
  double x,y,yaw,vx,vy,w,t,goal,err,dist,mix,steer,lag,slip,step,minimum;
  int count;
  void reset(double hard){
    memory.clear();x=y=t=0;minimum=10;
    yaw=uniform(-.12,.12);vx=uniform(0,.18);vy=w=0;
    lag=uniform(.11,.24);slip=uniform(.72,1.15);
    goal=uniform(4.65,5.8);
    double p=uniform(0,1),sign=uniform(0,1)<.5?-1.:1.;
    count=1;
    if(p<.29){
      carts[0].place(uniform(3.55,4.55),uniform(-.40,.40),-uniform(.20,.38+.14*hard),0,0,0,0);
    }else if(p<.40){
      carts[0].place(uniform(2.1,3.4),uniform(-.58,.58),0,0,0,0,0);
    }else if(p<.95){
      count=uniform(0,1)<hard*.32?2:1;
      for(int j=0;j<count;j++){
        double side=sign*(j?-1:1),v=uniform(.42,.70+.12*hard);
        double offset=uniform(1.15+.42*hard,1.8+.65*hard);
        double pos=count==1?uniform(2.2,3.35):j?uniform(3.48,3.85):uniform(1.85,2.25);
        double wait=uniform(0,1)<.36?uniform(.6,2.3):0;
        carts[j].place(pos,side*offset,0,-side*v,j?uniform(1.6,4.):0,(offset+uniform(-.18,.18))/v,wait);
      }
    }else count=0;
    for(int j=0;j<count;j++)carts[j].update(0);
  }
  void observe(float *o){
    dist=hypot(goal-x,y);
    double bearing=atan2(-y,goal-x),c=cos(bearing),s=sin(bearing);
    err=remainder(bearing-yaw,360*rad);
    o[0]=sin(err);o[1]=cos(err);o[2]=min(dist/5,1.);
    // IMU/velocity estimates in the wheel-leg simulation have gait ripple.
    o[3]=(vx+uniform(-.08,.08))/.8;
    o[4]=(vy+uniform(-.10,.10))/.25;
    o[5]=(w+uniform(-.18,.18))/.7;
    double ax=x+.4075*cos(yaw),ay=y+.4075*sin(yaw);
    memory.erase(std::remove_if(memory.begin(),memory.end(),[&](Point p){return t-p.t>2.65;}),memory.end());
    for(int j=0;j<beams;j++){
      double phi=yaw+(j-6)*5*rad,d=4;
      for(double off:{-1.85,0.,1.85}){
        double ca=cos(phi+off*rad),sa=sin(phi+off*rad);
        for(int k=0;k<count;k++)d=min(d,carts[k].ray(ax,ay,ca,sa));
      }
      if(d<4)d=uniform(0,1)<.02?4:std::clamp(d+uniform(-.02,.02),.18,4.);
      if(d*cos(phi-bearing)+.4075*cos(err)>dist+.48)d=4;
      if(d<4)memory.push_back({ax+d*cos(phi),ay+d*sin(phi),t});
      o[6+j]=1-d/4;
    }
    // Warp observed returns, not object centres, into the current goal frame.
    std::fill(o+19,o+N,0.f);
    steer=0;
    for(auto p:memory){
      const double a=p.x-x,b=p.y-y,u=a*c+b*s,v=b*c-a*s,age=t-p.t;
      if(u<-.85||u>4.1||u>dist+.48||fabs(v)>2.25)continue;
      int slice=age<.16?0:age<.46?1:age<.86?2:age<1.46?3:4;
      double weight=sat((4.2-u)/3.9)*sat((u+.85)/.65);
      steer=max(steer,sat((2.65-age)/.7)*sat((u+.85)/.7));
      int j0=19+13*slice;
      for(int k=max(0,int(floor(v/.30))+5);k<=min(12,int(floor(v/.30))+8);k++)
        o[j0+k]=max(o[j0+k],float(weight*sat(1-fabs(v-.30*(k-6))/.44)));
    }
    mix=sat((dist-.45)/.60)*sat((1.1-fabs(err))/.45);
  }
  void advance(const float *a,float *row,double hard){
    const double base=min(.8,1.65*dist);
    const double v=base*max(0.,1-pow(err/.55,2));
    double speed=v+mix*(base*sat(1.2-fabs(err))*(.5+.5*tanh(.1+a[0]))-v);
    double side=steer*mix*.24*tanh(a[1]);
    double omega=turn(2.15*err-.18*w+steer*mix*.96*tanh(a[2]));
    double near=10;
    step=uniform(.092,.113);
    for(int j=0;j<3;j++){
      double dt=step/3;
      vx+=min(1.,dt/lag)*(speed-vx);
      vy+=min(1.,dt/(lag*1.15))*(slip*side-vy);
      w+=min(1.,dt/lag)*(omega-w);
      yaw+=dt*w;
      x+=dt*(vx*cos(yaw)-vy*sin(yaw));
      y+=dt*(vx*sin(yaw)+vy*cos(yaw));
      t+=dt;
      for(int k=0;k<count;k++){
        carts[k].update(t);
        near=min(near,carts[k].gap(x,y));
      }
    }
    minimum=min(near,minimum);
    double remaining=hypot(goal-x,y);
    bool hit=near<.64,arrived=remaining<.14,timeout=t>20;
    double risk=sat((1.24-near)/.60);
    double reward=5*(dist-remaining)-.068-2.35*risk*risk-.15*risk*vx*vx
      -.009*pow(vy/.25,2)-.012*pow(w/.7,2)-.012*y*y;
    row[0]=reward+(hit?-21:timeout?-9:arrived?6:0);
    row[1]=hit||timeout||arrived;
    row[2]=arrived;row[3]=count?minimum:0;row[4]=mix;row[5]=t;
    if(row[1])reset(hard);
  }
};
std::vector<Sim> sims;
}
extern "C" void nav_reset(int n,int seed,double hard,float *obs){
  rng.seed(seed);sims.resize(n);
  for(auto &sim:sims){sim.reset(hard);sim.observe(obs);obs+=N;}
}
extern "C" void nav_step(double hard,const float *actions,float *obs,float *info){
  for(auto &sim:sims){
    sim.advance(actions,info,hard);sim.observe(obs);
    actions+=3;obs+=N;info+=6;
  }
}
