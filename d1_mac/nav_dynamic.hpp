#pragma once
// Shared depth-history encoder and planar drive plant for the dynamic
// curricula. Sample the world only through a range query during observation.
#include "nav_ppo_plant.hpp"
namespace {
constexpr int N=6+beams+5*13;
struct DynamicState{
  std::vector<Point> memory;
  double x,y,yaw,vx,vy,w,t,goal,err,dist,mix,steer,lag,slip,step,minimum;
  int reflection=0;
  template<typename Range>
  void encode(float *o,Range ray,bool mirror){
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
        d=min(d,ray(ax,ay,ca,sa));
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
    if(!mirror||!steer)reflection=0;
    else if(!reflection){
      double bias=0;
      for(int k=0;k<13;k++)bias+=o[6+k]*(k-6);
      reflection=bias>0?-1:1;
    }
    if(reflection<0){
      for(int k:{0,4,5})o[k]*=-1;
      for(int j=6;j<N;j+=13)std::reverse(o+j,o+j+13);
    }
  }
  template<typename Update>
  double drive(const float *a,Update update,double room=-1,double retreat=0,bool adaptive=false){
    const double base=min(.8,1.65*dist);
    const double v=base*max(0.,1-pow(err/.55,2));
    double speed=v+mix*(base*sat(1.2-fabs(err))*(.5+.5*tanh(.1+a[0]))-v);
    double direction=reflection<0?-1:1;
    double side=direction*steer*mix*.24*tanh(a[1]);
    double omega=turn(2.15*err-.18*w+direction*steer*mix*.96*tanh(a[2]));
    if(room>=0){
      // Tight passages leave braking and reversing as the primary actions.
      double cap=.29+.13*room;
      double throttle=.5+.5*tanh(.45+a[0]);
      double back=.4*retreat;
      speed=min(v,cap)*(1-mix)+mix*(throttle*(cap+back)-back);
      if(adaptive){
        // One signed longitudinal action, using the whole navigation range.
        double reverse=.40;
        speed=(1-mix)*v+mix*((base+reverse)*(.5+.5*tanh(.18+a[0]))-reverse);
      }
      side*=room;
      omega=turn(2.15*err-.18*w+room*direction*steer*mix*.96*tanh(a[2]));
    }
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
      near=min(near,update(dt));
    }
    minimum=min(near,minimum);
    return near;
  }
};
}
