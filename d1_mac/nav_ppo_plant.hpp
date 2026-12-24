#pragma once
// Training geometry shared by the static and moving obstacle curricula.
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
using std::min;
using std::max;
namespace {
constexpr int beams=13;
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
}
