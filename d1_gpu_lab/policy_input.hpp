#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace d1_gpu_lab {

using ActorFrame = std::array<float, 57>;
using RayRanges = std::array<float, 4>;  // metres, left near/far then right near/far
using RayPacket = std::array<float, 8>;
inline constexpr RayRanges no_returns{1.5F, 1.5F, 1.5F, 1.5F};

struct RawActorSensors {
  std::array<float, 3> gyro_body_rad_s{};
  std::array<float, 4> imu_quat_wxyz{1.F, 0.F, 0.F, 0.F};
  std::array<float, 3> command_vx_vy_wz{};
  std::array<float, 16> joint_q_rad{};
  std::array<float, 16> joint_dq_rad_s{};
  std::array<float, 16> last_clipped_action{};
  RayRanges wheelpath_ranges_m = no_returns;
};

template<std::size_t N>
inline void require_finite(const std::array<float, N>& values) {
  for (float v : values)
    if (!std::isfinite(v)) throw std::invalid_argument("non-finite D1 actor sensor");
}

// Called on measured range returns in the installed body-fixed beams at their capture time.
inline RayPacket range_packet(const RayRanges& ranges) {
  constexpr std::array<float, 4> down_sines{0.819152044F, 0.601815023F, 0.819152044F, 0.601815023F};
  RayPacket out{};
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    if (std::isfinite(ranges[i]) && ranges[i] >= 0.F && ranges[i] < 1.5F) {
      out[i] = 0.489374F - ranges[i] * down_sines[i];
      out[4 + i] = 1.F;
    }
  }
  return out;
}

// State is per robot: gyro low-pass, ten sensor frames and a two-tick measured-range FIFO.
template<bool Perceptive>
class PolicyInput {
 public:
  using Input = std::array<float, 627 + (Perceptive ? 8 : 0)>;

  void reset() {
    first_ = true;
    filtered_ = {};
    queue_ = {};
  }

  Input step(const RawActorSensors& sensors) {
    require_finite(sensors.gyro_body_rad_s);
    require_finite(sensors.imu_quat_wxyz);
    require_finite(sensors.command_vx_vy_wz);
    require_finite(sensors.joint_q_rad);
    require_finite(sensors.joint_dq_rad_s);
    require_finite(sensors.last_clipped_action);
    const auto& q = sensors.imu_quat_wxyz;
    const float norm = std::sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    if (!std::isfinite(norm) || norm < 1e-12F) throw std::invalid_argument("invalid D1 IMU orientation");
    const float w = q[0]/norm, x = q[1]/norm, y = q[2]/norm, z = q[3]/norm;
    ActorFrame frame{};
    // Body-frame gravity is R(body-to-world)^T * [0,0,-1].
    frame[3] = 2.F*w*y - 2.F*z*x;
    frame[4] = -2.F*w*x - 2.F*z*y;
    frame[5] = -1.F + 2.F*(x*x + y*y);
    constexpr std::array<float, 3> lower{-1.F, -.5F, -1.5F}, upper{2.F, .5F, 1.5F}, scale{2.F, 2.F, .25F};
    for (std::size_t i = 0; i < 3; ++i) {
      frame[i] = .25F*(.97F*sensors.gyro_body_rad_s[i] + .03F*filtered_[i]);
      frame[6+i] = std::clamp(sensors.command_vx_vy_wz[i], lower[i], upper[i])*scale[i];
    }
    constexpr std::array<float, 4> nominal{0.F, .8F, -1.5F, 0.F};
    for (std::size_t i = 0; i < 16; ++i) {
      frame[9+i] = i%4 == 3 ? 0.F : sensors.joint_q_rad[i]-nominal[i%4];
      frame[25+i] = .05F*sensors.joint_dq_rad_s[i];
      frame[41+i] = sensors.last_clipped_action[i];
    }
    return step(frame, sensors.wheelpath_ranges_m);
  }

  // Callers with an already validated v2 frame can keep providing it directly.
  Input step(const ActorFrame& frame, const RayRanges& ranges = no_returns) {
    require_finite(frame);
    for (std::size_t i : {3u, 7u, 11u, 15u})
      if (frame[9+i] != 0.F) throw std::invalid_argument("wheel position slot must be zero");
    for (std::size_t i = 41; i < 57; ++i)
      if (std::abs(frame[i]) > 1.F) throw std::invalid_argument("previous action is not clipped");
    for (std::size_t i = 0; i < 3; ++i) filtered_[i] = 4.F*frame[i];
    if (first_) {
      history_.fill(frame);
      first_ = false;
    }
    Input result;
    auto next = std::copy(frame.begin(), frame.end(), result.begin());
    for (const auto& past : history_) next = std::copy(past.begin(), past.end(), next);
    if constexpr (Perceptive) {
      std::copy(queue_[0].begin(), queue_[0].end(), next);
      queue_[0] = queue_[1];
      queue_[1] = range_packet(ranges);
    }
    std::rotate(history_.begin(), history_.begin()+1, history_.end());
    history_.back() = frame;
    return result;
  }

 private:
  std::array<float, 3> filtered_{};
  std::array<ActorFrame, 10> history_{};
  std::array<RayPacket, 2> queue_{};
  bool first_ = true;
};

}  // namespace d1_gpu_lab
