// Offline forward-rollout worker for jump_step_search.py. The bar is a
// clearance objective in this search, not a support surface. Production
// verification in test_jump_step.py inserts an actual collidable bar.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr int knots = 7;
constexpr int params = 1 + 3*knots;

double limit(double x, double m) { return std::clamp(x,-m,m); }

void action(const double* w, double x, double* out) {
    for (int a=0; a<2; ++a) {
        auto q = w + a*params;
        double phase = (x+(a ? -.201 : .175)+q[0])/.04;
        int k = std::floor(phase)+5;
        for (int j=0; j<3; ++j) {
            auto at = [&](int i){ return i<0 || i>=knots ? 0. : q[1+i*3+j]; };
            double u = phase-std::floor(phase);
            out[a*3+j] = (1.-u)*at(k) + u*at(k+1);
        }
    }
}

// 250 Hz joint torque loop. Two wheel pairs share axle commands.
void control(mjData* d, double wheel, const double* prev) {
    for (int leg=0; leg<4; ++leg) {
        int a = (leg/2)*3, b = leg*4;
        auto q = d->qpos+7+b;
        auto v = d->qvel+6+b;
        d->ctrl[b]   = limit(-450*q[0]-12*v[0],80);
        d->ctrl[b+1] = limit(450*(.8+limit(prev[a],.25)-q[1])-12*v[1],80);
        d->ctrl[b+2] = limit(450*(-1.5+limit(prev[a+1],.4)-q[2])-12*v[2],80);
        d->ctrl[b+3] = limit(.5*(limit(wheel+prev[a+2],20)-v[3]),4);
    }
}

void simulate(const mjModel* m, mjData* d, int front, int rear, const double* w,
              double shift, double bias, double* result) {
    constexpr double speed = .80;
    double vx = speed+.01, ix = .027;
    d->qpos[0] = -.505+shift;
    d->qvel[0] = vx;
    double prev[6]={}, wheel=13.79*speed+.4, now[6];
    double gap[2]={5,5}, over[2]={5,5}, pitch=0, low=5, high=0, error=0, air=0;
    int ns=0, lost=0;
    for (int t=0; t<95 && d->qpos[0]<=.54; ++t) {
        ++ns;
        action(w,d->qpos[0]+bias,now);
        // Scalar surrogate for the longitudinal speed regulator. Use the
        // previous command for one tick to reproduce actuator latency.
        vx += .18*(d->qvel[0]-vx);
        ix = limit(ix+.02*(speed-vx),.08);
        double next = 13.79*(speed+limit(.75813*(speed-vx)+.69221*ix,.15))+.4;
        for (int h=0; h<10; ++h) {
            if (h%2==0) control(d,wheel,prev);
            mj_step(m,d);
            pitch = std::max(pitch,std::abs(2*std::asin(d->qpos[5])));
            low = std::min(low,d->qvel[0]);
            high = std::max(high,d->qvel[0]);
            error += std::abs(d->qvel[0]-speed);
            lost = d->ncon ? 0 : lost+1;
            air = std::max(air,lost*.002);
            // Straight, symmetric rollouts. Score left circles against a
            // 40 mm deep, 50 mm tall rectangle. Check all four in the test.
            for (int a=0; a<2; ++a) {
                auto z = d->geom_xpos+(a ? rear : front)*3;
                double x = std::abs(z[0]), dz = z[2]-.087;
                double dist = std::hypot(std::max(0.,x-.02),std::max(0.,dz+.037))-.087;
                gap[a] = std::min(gap[a],dist);
                if (x<.021) over[a] = std::min(over[a],dz-.05);
            }
        }
        std::memcpy(prev,now,sizeof(prev));
        wheel = next;
    }
    const double stats[] = {gap[0],gap[1],over[0],over[1],pitch,low,high,error/(ns*10),air,d->qvel[0]};
    std::memcpy(result,stats,sizeof(stats));
}
} // namespace

extern "C" void rollout(const mjModel* m, const mjData* start, int front, int rear,
                        const double* w, int count, int workers, double shift,
                        double bias, double* out) {
    std::atomic<int> head{0};
    std::vector<std::thread> threads;
    for (int k=0; k<workers; ++k) {
        threads.emplace_back([&](){
            mjData* d = mj_makeData(m);
            for (int i=head++; i<count; i=head++) {
                mj_copyData(d,m,start);
                simulate(m,d,front,rear,w+i*2*params,shift,bias,out+i*10);
            }
            mj_deleteData(d);
        });
    }
    for (auto& t : threads) t.join();
}
