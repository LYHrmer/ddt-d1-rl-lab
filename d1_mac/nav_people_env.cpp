// PPO training surrogate. Only depth rays, odometry, corridor clearance
// and the relative waypoint enter the actor. Ground truth is used to simulate and score.
#include "nav_dynamic.hpp"
namespace {
#ifdef D1_DENSITY
constexpr bool adaptive=true;
#else
constexpr bool adaptive=false;
#endif
constexpr int width=N+(adaptive?7:1);
double side(){return uniform(0,1)<.5?-1.:1.;}
struct Walker{
  enum Path{straight,diagonal,turn,leaving,pass} path;
  double x,y,r,vx,vy,delay,hold,waitY,dodge;
  double ray(double ax,double ay,double ca,double sa)const{
    double a=x-ax,b=y-ay,z=a*ca+b*sa,l=a*sa-b*ca;
    if(z<.18||fabs(l)>r)return 4;
    double d=z-sqrt(max(0.,r*r-l*l));
    return d>=.18?d:4;
  }
  void advance(double t,double dt,double rx,double ry){
    if(t<delay||fabs(y)>3.1||x<-.85||(fabs(y)>2.62&&vy*y>0))return;
    if(hold>0&&(y-waitY)*vy>=0){hold-=dt;return;}
    // Oncoming walkers may turn away. Crossing walkers can hesitate.
    // Both are mixed with non-cooperative walkers at training time.
    if(path==pass){
      // Responsive pedestrian anticipates D1 and steps aside before the
      // second (non-cooperating) crossing appears in the camera.
      if(x-rx < -vx*1.85+1.84&&x>rx-.68)vy=std::clamp(2.4*(1.55*dodge-y),-1.08,1.08);
      else vy=0;
    }else if(dodge&&vx<-.5&&x-rx<2.3&&fabs(y-ry)<1.1&&x>rx-.4)vy=.64*dodge;
    if(path==diagonal){
      if(dodge&&x-rx>-.45&&fabs(y)<1.05&&fabs(y)>.73&&x-rx<1.9)return;
      if(vy*y>0){path=turn;vx=-.91;vy*=.48;dodge=0;}
    }else if(path==turn&&fabs(y)>.50){path=leaving;vx=-.15;vy*=2;}
    x+=dt*vx;y+=dt*vy;
  }
};
struct Crowd:DynamicState{
  std::array<Walker,12> walkers;
  Box pillar;
  int count;
  bool occlusion=false;
  void add(double X,double Y,double Vx,double Vy,double delay=0,double wait=0,
           double at=0,double dodge=0){
    walkers[count++]={Walker::straight,X,Y,uniform(.19,.26),Vx,Vy,delay,wait,at,dodge};
  }
  void group(double X,double S,double delay,double wait){
    double v=uniform(.64,1.09);
    for(int i=0;i<3;i++){
      double dy=i==0?-.58:0;
      add(X+(i==0?.08:i==1?-.30:.30),S*(2.24-dy),0,-S*v,
          delay,wait+uniform(0,.36),S*(-.18-dy));
    }
  }
  double wallX,room,retreat;
  double lastRange,lastScan,density,alert;
  void waves(double s){
    // Independent crossing streams with staggered departure and occasional pauses.
    occlusion=uniform(0,1)<.55;
    if(occlusion){
      pillar.set(uniform(1.72,1.94),s*uniform(1.12,1.24),0);
      pillar.w=pillar.h=uniform(.37,.43);
      add(uniform(2.04,2.26),-s*uniform(1.8,2.23),-.29,s*uniform(.72,1.2),
          uniform(.02,.47),0,0,uniform(0,1)<.5?1:0);
      walkers[count-1].path=Walker::diagonal;
    }
    for(int lane=0;lane<(occlusion?3:4);lane++){
      const int n=occlusion?(lane==0?3:4):2;
      const double sign=occlusion?(lane%2?-s:s):(lane<2?s:-s);
      double X=(occlusion?2.68:1.82)+lane*(occlusion?.56:.63)+uniform(-.10,.10);
      double delay=occlusion?.64+1.34*lane:lane<2?.14:2.7;
      delay=max(.0,delay+uniform(-.38,.87));
      const double v=uniform(.85,1.36),start=uniform(1.13,1.42)+(occlusion?0:.49);
      for(int i=0;i<n;i++){
        double y=start+.54*i;
        add(X,sign*y,0,-sign*v,delay,uniform(0,1)<.14?uniform(.30,1.10):0);
      }
    }
  }
  void reset(double hard){
    memory.clear();count=reflection=0;x=y=t=0;minimum=10;
    yaw=uniform(-.11,.11);vx=uniform(0,.12);vy=w=0;
    lag=uniform(.12,.26);slip=uniform(.68,1.12);
    goal=uniform(4.55,5.18);
    wallX=goal+uniform(.85,1.7);
    const double p=uniform(0,1),s=side(),maxSpeed=.90+.46*hard;
    lastRange=4;lastScan=-10;density=alert=0;
    if(adaptive&&uniform(0,1)<.06+.18*hard){waves(s);return;}
    // Include a staggered second crossing, often outside the initial
    // horizontal field of view. An oncoming person sometimes yields early.
    // Staggered crossings reuse this lane's previous static pillar layout
    // (initially open). Reset walkers, sensor history and motion every time.
    if(adaptive&&p>.66){
      if(p>.77){
        add(uniform(4.32,4.84),uniform(-.22,.22),-uniform(.64,.98),0,0,0,0,side());
        walkers[count-1].path=Walker::pass;
      }
      else add(uniform(1.94,2.44),s*uniform(2.3,2.85),0,-s*uniform(.64,1.29),uniform(0,.68));
      add(uniform(3.37,3.91),-s*uniform(2.25,2.84),0,s*uniform(.69,1.17),
          p>.77?uniform(2.30,3.45):uniform(1.42,2.38));
      return;
    }
    occlusion=p<.34;
    if(occlusion){
      // A real occluder, also included in the collision distance.
      pillar.set(uniform(1.74,1.96),s*uniform(1.15,1.24),0);
      pillar.w=pillar.h=uniform(.37,.43);
      add(uniform(2.57,3.06),s*uniform(2.3,2.86),0,-s*uniform(.96,maxSpeed+.18),
          uniform(.56,1.85));
      if(p<.22*hard){
        group(uniform(3.42,3.7),-s,uniform(1.12,3.22),uniform(.4,1.95));
        add(uniform(2.49,2.62),-s*uniform(1.88,2.11),-.41,s*uniform(.79,1.05),
            uniform(.08,.54),0,0,uniform(0,1)<.5?1:0);
        walkers[count-1].path=Walker::diagonal;
      }
    }else if(p<.54){
      group(uniform(2.55,2.96),s,uniform(0,1.35),uniform(.65,2.64));
      if(uniform(0,1)<.95)add(uniform(3.55,3.9),s*uniform(.27,.72),0,0);
    }else if(p<.78){
      add(uniform(4.27,4.84),uniform(-.28,.28),-uniform(.54,.70+.26*hard),0,0,0,0,
          uniform(0,1)<.34?side():0);
      if(uniform(0,1)<hard*.92)add(uniform(3.38,3.9),2.54*s,0,-s*uniform(.63,maxSpeed),
            uniform(1.92,3.15));
    }else if(p<.951){
      add(uniform(1.95,2.55),s*uniform(2.,2.92),0,-s*uniform(.66,maxSpeed),uniform(0,.82));
      if(uniform(0,1)<.94*hard)add(uniform(3.32,3.95),-s*uniform(2.,2.9),0,s*uniform(.65,maxSpeed),
          uniform(1.25,2.68),uniform(0,.75));
    }
  }
  void observe(float *o){
    encode(o,[&](double ax,double ay,double ca,double sa){
      double d=occlusion?pillar.ray(ax,ay,ca,sa):4;
      if(ca>0)d=min(d,(wallX-ax)/ca);
      if(fabs(sa)>.01)d=min(d,((sa>0?3.2:-3.2)-ay)/sa);
      for(int k=0;k<count;k++)d=min(d,walkers[k].ray(ax,ay,ca,sa));
      return d;
    },true);
    double gap=wallX-goal;
    if(occlusion)for(int i=0;i<=10;i++){
      double q=min(dist,2.4)*i/(10*max(dist,.001));
      gap=min(gap,pillar.gap(x+q*(goal-x),y*(1-q)));
    }
    room=sat((gap-.84)/.18);
    double closest=*std::max_element(o+6,o+19);
    retreat=sat((closest*4-2.60)/.65);
    o[N]=room;
    if(adaptive){
      // Exclude mapped returns. Measure occupied FOV, approach and persistence
      // exclusively from simulated camera frames, with no walker state.
      double range=4,occupied=0;
      for(int j=0;j<beams;j++){
        double d=4*(1-o[6+(reflection<0?12-j:j)]),phi=yaw+(j-6)*5*rad;
        double u=x+.4075*cos(yaw)+d*cos(phi),v=y+.4075*sin(yaw)+d*sin(phi);
        if(d>=4||wallX-u<.14||fabs(v)>3.06||(occlusion&&pillar.gap(u,v)<.14))continue;
        occupied+=sat((3.6-d)/1.6)/beams;range=min(range,d);
      }
      double dt=t-lastScan;
      double closing=dt>.24?0:sat((lastRange-range)/dt/1.65);
      double risk=sat((2.16-range+.76*closing)/1.84);
      density=max(occupied,density*exp(-dt/.44));
      alert=max(risk,alert*exp(-dt/.51));
      lastRange=range;lastScan=t;
      o[N+1]=occupied;o[N+2]=density;o[N+3]=closing;
      o[N+4]=risk;o[N+5]=alert;o[N+6]=1-range/4;
    }
  }
  void advance(const float *a,float *row,double hard){
    double personal=10,pending=0;
    if(adaptive)for(int k=0;k<count;k++){
      const auto &p=walkers[k];
      // A lateral entrant can remain outside the front camera's FOV until
      // the last moment. Penalize kinetic energy near *future* conflicts.
      if(p.x>x-.10&&p.y*p.vy<0&&max(0.,p.delay-t)+fabs(p.y/p.vy)<6.8)
        pending=max(pending,sat((4.1-(p.x-x))/1.9));
    }
    double near=drive(a,[&](double dt){
      for(int k=0;k<count;k++){
        auto &p=walkers[k];
        p.advance(t,dt,x,y);
        personal=min(personal,hypot(x-p.x,y-p.y)-p.r);
      }
      double gap=min(personal,min(wallX-x,3.2-fabs(y)));
      return occlusion?min(gap,pillar.gap(x,y)):gap;
    },room,retreat,adaptive);
    double remaining=hypot(goal-x,y);
    bool hit=near<.63,arrived=remaining<.14&&!hit,timeout=t>27;
    double risk=sat((1.04-personal)/.41),wall=sat((.76-near)/.13);
    double reward=7*(dist-remaining)-.061-1.25*risk*risk-.56*wall*wall
      -.55*risk*vx*vx-.014*pow(vy/.25,2)-.015*pow(w/.7,2)-.026*y*y;
    if(adaptive){
      // Prefer efficient crossings while penalizing intrusions and closing
      // speed near people. Neither the route nor a target speed is labelled.
      double exposure=sat((1.18-personal)/.55);
      reward=6.1*(dist-remaining)-.092-1.14*exposure*exposure-.76*wall*wall
        -1.48*exposure*pow(max(0.,vx),2)-.016*pow(vy/.25,2)
        -.021*pow(w/.7,2)-.027*y*y
        -1.85*pending*pow(max(vx-.04,0.),2)-.32*pow(min(0.,vx),2);
    }
    row[0]=reward+(hit?(adaptive?-36:-23):arrived?7:timeout?-9:0);
    row[1]=hit||timeout||arrived;
    row[2]=arrived;row[3]=count?minimum:0;row[4]=mix;row[5]=t;
    if(row[1])reset(hard);
  }
};
std::vector<Crowd> sims;
}
extern "C" void nav_reset(int n,int seed,double hard,float *obs){
  rng.seed(seed);sims.clear();sims.resize(n);
  for(auto &sim:sims){sim.reset(hard);sim.observe(obs);obs+=width;}
}
extern "C" void nav_step(double hard,const float *actions,float *obs,float *info){
  for(auto &sim:sims){
    sim.advance(actions,info,hard);sim.observe(obs);
    actions+=3;obs+=width;info+=6;
  }
}
