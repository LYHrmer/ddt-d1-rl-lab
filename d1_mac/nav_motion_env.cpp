// Moving obstacle curriculum. Positions and velocities are private to the
// training world. The policy receives depth observations and odometry only.
#include "nav_dynamic.hpp"
namespace {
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
struct Sim:DynamicState{
  std::array<Cart,2> carts;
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
    encode(o,[&](double ax,double ay,double ca,double sa){
      double d=4;
      for(int k=0;k<count;k++)d=min(d,carts[k].ray(ax,ay,ca,sa));
      return d;
    },false);
  }
  void advance(const float *a,float *row,double hard){
    double near=drive(a,[&](double){
      double gap=10;
      for(int k=0;k<count;k++){
        carts[k].update(t);
        gap=min(gap,carts[k].gap(x,y));
      }
      return gap;
    });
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
