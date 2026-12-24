// Lightweight PPO training plant. Ground truth is private to ray casting,
// contact tests and rewards. No obstacle list is passed to the actor.
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
using std::min;
using std::max;
namespace {
constexpr int N=31, beams=13;
constexpr double rad=3.141592653589793/180;
double sat(double a){return std::clamp(a,0.,1.);}
double turn(double a){return std::clamp(a,-.68,.68);}
std::mt19937 rng;
double uniform(double a,double b){return a+(b-a)*double(rng())/4294967296.;}

struct Box{
  double x,y,w,h,c,s;
  void set(double u,double v,double a){
    x=u;y=v;w=uniform(.17,.36);h=uniform(.18,.38);c=cos(a);s=sin(a);
  }
  double gap(double X,double Y)const{
    double u=X-x,v=Y-y;
    return hypot(max(0.,fabs(c*u+s*v)-w),max(0.,fabs(c*v-s*u)-h));
  }
  double ray(double X,double Y,double C,double S)const{
    double u=X-x,v=Y-y,dx=c*C+s*S,dy=c*S-s*C;
    double a=-(c*u+s*v),b=-(c*v-s*u);
    if(fabs(dx)<1e-9)dx=1e-9;
    if(fabs(dy)<1e-9)dy=1e-9;
    double m=a/dx,n=b/dy,rx=fabs(w/dx),ry=fabs(h/dy);
    double t=max(m-rx,n-ry);
    return t>=.18 && t<=min(m+rx,n+ry)?t:4.;
  }
};
struct Point{double x,y,t;};
struct Sim{
  std::array<Box,3> boxes;
  std::vector<Point> memory;
  int count;
  double x,y,yaw,vx,vy,w,t,goal,err,dist,mix,lag,slip,step,minimum;
  void reset(double hard){
    memory.clear();x=y=t=0;minimum=10;
    yaw=uniform(-.23,.23);vx=uniform(0,.78);vy=w=0;
    step=uniform(.105,.155);lag=uniform(.11,.25);slip=uniform(.72,1.14);
    double first=uniform(2.55-.7*hard,3.75);
    double side=uniform(-.69,.69);
    if(uniform(0,1)<.20)side=uniform(-.13,.13);
    boxes[0].set(first,side,uniform(-.44,.44)*hard);
    count=1;
    if(uniform(0,1)<.32*hard){
      boxes[1].set(first+uniform(2.9,4.4),uniform(-.6,.6),uniform(-.4,.4));
      count++;
    }
    goal=boxes[count-1].x+uniform(1.65,3.65);
    if(uniform(0,1)<.4*hard){
      boxes[count].set(first+uniform(-1.,1.),(uniform(0,1)>.5?1:-1)*uniform(2.45,3.6),0);
      count++;
    }
  }

  void observe(float *o){
    dist=hypot(goal-x,y);
    const double bearing=atan2(-y,goal-x),c=cos(bearing),s=sin(bearing);
    err=remainder(bearing-yaw,360*rad);
    o[0]=sin(err);o[1]=cos(err);o[2]=min(dist/5,1.);
    o[3]=vx/.8;o[4]=vy/.25;o[5]=w/.7;
    const double ax=x+.4075*cos(yaw),ay=y+.4075*sin(yaw);
    memory.erase(std::remove_if(memory.begin(),memory.end(),[&](Point p){return p.t<t-4.5;}),memory.end());
    for(int j=0;j<beams;j++){
      double phi=yaw+(j-6)*5*rad,d=4;
      for(double off:{-1.7,0.,1.7}){
        double ca=cos(phi+off*rad),sa=sin(phi+off*rad);
        for(int k=0;k<count;k++)d=min(d,boxes[k].ray(ax,ay,ca,sa));
      }
      if(d<4)d=uniform(0,1)<.018?4:std::clamp(d+uniform(-.025,.025),.18,4.);
      if(d<4)memory.push_back({ax+d*cos(phi),ay+d*sin(phi),t});
      o[6+j]=1-d/4;
    }
    // Eleven overlapping strips along the direction of the waypoint.
    std::fill(o+19,o+30,0.f);
    mix=0;
    for(const auto &p:memory){
      const double a=p.x-x,b=p.y-y,u=a*c+b*s,v=b*c-a*s;
      if(u<-.95||u>3.95||u>dist+.7||fabs(v)>1.65)continue;
      double gap=hypot(v,max({-u,u-dist,0.}));
      mix=max(mix,sat((.95-gap)/.24)*sat((3.95-u)/1.15));
      double weight=sat((4-u)/3.6)*sat((u+.95)/.75);
      for(int k=max(0,int(floor(v*4))+4);k<=min(10,int(floor(v*4))+7);k++)
        o[19+k]=max(o[19+k],float(weight*sat(1-fabs(v-.25*(k-5))/.38)));
    }
    mix*=sat((1.25-fabs(err))/.50);
    o[30]=mix;
  }
  void advance(const float *a,float *row,double hard){
    double base=min(.8,1.65*dist);
    double v=base*max(0.,1-pow(err/.55,2));
    double speed=v+mix*(base*sat(1.2-fabs(err))* (.5+.5*tanh(.58+a[0]))-v);
    double side=mix*.24*tanh(a[1]);
    double omega=turn(2.15*err-.18*w+mix*.96*tanh(a[2]));
    double near=10;
    for(int j=0;j<3;j++){
      double dt=step/3;
      vx+=min(1.,dt/lag)*(speed-vx);
      vy+=min(1.,dt/(lag*1.15))*(slip*side-vy);
      w+=min(1.,dt/lag)*(omega-w);
      yaw+=dt*w;
      x+=dt*(vx*cos(yaw)-vy*sin(yaw));
      y+=dt*(vx*sin(yaw)+vy*cos(yaw));
      for(int k=0;k<count;k++)near=min(near,boxes[k].gap(x,y));
    }
    t+=step;minimum=min(near,minimum);
    double remaining=hypot(goal-x,y);
    bool hit=near<.54,arrived=remaining<.14,timeout=t>goal*2.8+5;
    double risk=sat((1.04-near)/.50);
    double reward=7*(dist-remaining)-.115-1.25*risk*risk-.13*risk*vx*vx
      -.016*pow(vy/.25,2)-.018*pow(w/.7,2)-.012*y*y;
    row[0]=reward+(hit?-17:timeout?-7:arrived?5:0);
    row[1]=hit||timeout||arrived;
    row[2]=arrived;row[3]=minimum;row[4]=mix;row[5]=t;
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
