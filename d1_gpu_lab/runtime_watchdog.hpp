#pragma once

#include "local_elevation_map.hpp"

#include <array>
#include <cstdint>
#include <ostream>

namespace d1_gpu_lab {

using Micros = std::int64_t;
inline constexpr Micros NO_TIMESTAMP = -1;

enum class RuntimeState { INIT, IDLE, PREPARE, RL_ACTIVE, FAULT_LATCHED };

enum Fault : std::uint32_t {
  IMU_TIMEOUT = 1U << 0,
  MOTOR_TIMEOUT = 1U << 1,
  INFERENCE_TIMEOUT = 1U << 2,
  COMMAND_TIMEOUT = 1U << 3,
  LIDAR_TIMEOUT = 1U << 4,
  NONFINITE_OBSERVATION = 1U << 5,
  NONFINITE_ACTION = 1U << 6,
  EXCESS_TILT = 1U << 7,
  CLOCK_FAULT = 1U << 8,
  INFERENCE_ERROR = 1U << 9,
};

struct RuntimeSample {
  Micros now_us = 0;
  Micros imu_us = NO_TIMESTAMP, motor_us = NO_TIMESTAMP, command_us = NO_TIMESTAMP;
  Micros last_valid_lidar_us = NO_TIMESTAMP;
  Vector3 command{};
  float tilt_rad = 0.F;
};

struct RuntimeAges {
  Micros imu_us, motor_us, command_us, lidar_us, inference_us;
};

struct RuntimeDecision {
  RuntimeState state;
  std::uint32_t fault_mask;
  Vector3 effective_command;
  RuntimeAges ages;
};

template<std::size_t N>
inline bool all_finite(const std::array<float, N>& values) noexcept {
  for (float v : values)
    if (!std::isfinite(v)) return false;
  return true;
}

// Owned by the independent motor/supervisor tick. The inference worker sends
// completion events with the ticket issued by begin_inference(). A timeout
// can latch from poll() even if the worker never returns.
class RuntimeWatchdog {
 public:
  static constexpr Micros IMU_LIMIT_US = 20'000, MOTOR_LIMIT_US = 100'000;
  static constexpr Micros INFERENCE_LIMIT_US = 50'000, COMMAND_LIMIT_US = 500'000, LIDAR_LIMIT_US = 500'000;
  using Ticket = std::uint64_t;  // Zero indicates the request was rejected.

  RuntimeDecision poll(const RuntimeSample& sample) noexcept {
    check_clock(sample.now_us);
    const auto a = ages(sample);
    latch(sensor_faults(sample, a));
    check_inference_deadline(sample.now_us);
    if (state_ == RuntimeState::INIT) state_ = RuntimeState::IDLE;
    const bool expired = stale(a.command_us, COMMAND_LIMIT_US);
    return {state_, latched_ | (expired ? COMMAND_TIMEOUT : 0U),
            state_ == RuntimeState::RL_ACTIVE && !expired ? sample.command : Vector3{}, a};
  }

  bool prepare(const RuntimeSample& sample) noexcept {
    if (poll(sample).state != RuntimeState::IDLE) return false;
    enter_prepare();
    return true;
  }

  bool activate(const RuntimeSample& sample) noexcept {
    if (poll(sample).state != RuntimeState::PREPARE || pending_ ||
        stale(age(sample.now_us, last_result_us_), INFERENCE_LIMIT_US)) return false;
    state_ = RuntimeState::RL_ACTIVE;
    return true;
  }

  Ticket begin_inference(const RuntimeSample& sample, const ActorObservation& observation) noexcept {
    poll(sample);
    if (!all_finite(observation)) latch(NONFINITE_OBSERVATION);
    if (state_ != RuntimeState::PREPARE && state_ != RuntimeState::RL_ACTIVE) return 0;
    if (pending_) return 0;  // The original deadline remains in force.
    ++serial_;
    if (!serial_) ++serial_;
    pending_ = serial_;
    inference_started_us_ = sample.now_us;
    return pending_;
  }

  bool finish_inference(Micros now_us, Ticket ticket, const ActorAction& action) noexcept {
    if (!ticket || ticket != pending_) return false;  // Late reply from an obsolete arm.
    check_clock(now_us);
    check_inference_deadline(now_us);
    if (!all_finite(action)) latch(NONFINITE_ACTION);
    if (state_ == RuntimeState::FAULT_LATCHED) return false;
    pending_ = 0;
    last_result_us_ = now_us;
    return true;
  }

  void report_inference_error(Ticket ticket) noexcept {
    if (ticket && ticket == pending_) latch(INFERENCE_ERROR);
  }

  void report_bad_observation() noexcept { latch(NONFINITE_OBSERVATION); }

  bool clear_fault_and_rearm(const RuntimeSample& sample) noexcept {
    if (state_ != RuntimeState::FAULT_LATCHED || !check_clock(sample.now_us) ||
        sensor_faults(sample, ages(sample))) return false;
    latched_ = 0;
    enter_prepare();
    return true;
  }

  // Use at the motor boundary. Hard latch is literal zero torque. Lost command
  // uses dissipative damping from the fresh motor sample while the command is
  // forced to zero, so a previously issued drive action cannot keep pushing.
  ActorAction gate_torque(const RuntimeSample& sample, const ActorAction& requested,
                          const ActorAction& joint_rates) noexcept {
    if (!all_finite(joint_rates)) latch(NONFINITE_OBSERVATION);
    if (!all_finite(requested)) latch(NONFINITE_ACTION);
    const auto d = poll(sample);
    if (d.state != RuntimeState::RL_ACTIVE) return {};
    if (!(d.fault_mask & COMMAND_TIMEOUT)) return requested;
    ActorAction damping{};
    for (std::size_t i = 0; i < damping.size(); ++i) {
      const bool wheel = i % 4 == 3;
      const float limit = wheel ? 12.F : 80.F;
      damping[i] = std::clamp(-(wheel ? .5F : 1.5F) * joint_rates[i], -limit, limit);
    }
    return damping;
  }

 private:
  static Micros age(Micros now, Micros stamp) noexcept {
    return stamp >= 0 && now >= stamp ? now - stamp : NO_TIMESTAMP;
  }

  static bool stale(Micros elapsed, Micros limit) noexcept { return elapsed < 0 || elapsed > limit; }

  RuntimeAges ages(const RuntimeSample& s) const noexcept {
    return {age(s.now_us, s.imu_us), age(s.now_us, s.motor_us), age(s.now_us, s.command_us),
            age(s.now_us, s.last_valid_lidar_us), age(s.now_us, pending_ ? inference_started_us_ : last_result_us_)};
  }

  static std::uint32_t sensor_faults(const RuntimeSample& s, const RuntimeAges& a) noexcept {
    std::uint32_t bits = 0;
    if (stale(a.imu_us, IMU_LIMIT_US)) bits |= IMU_TIMEOUT;
    if (stale(a.motor_us, MOTOR_LIMIT_US)) bits |= MOTOR_TIMEOUT;
    if (stale(a.lidar_us, LIDAR_LIMIT_US)) bits |= LIDAR_TIMEOUT;
    if (!std::isfinite(s.tilt_rad) || s.tilt_rad < 0.F || !all_finite(s.command)) bits |= NONFINITE_OBSERVATION;
    if (s.tilt_rad > .90F) bits |= EXCESS_TILT;
    return bits;
  }

  void check_inference_deadline(Micros now_us) noexcept {
    if ((pending_ && stale(age(now_us, inference_started_us_), INFERENCE_LIMIT_US)) ||
        (state_ == RuntimeState::RL_ACTIVE && stale(age(now_us, last_result_us_), INFERENCE_LIMIT_US)))
      latch(INFERENCE_TIMEOUT);
  }

  bool check_clock(Micros now_us) noexcept {
    if (now_us < 0 || now_us < last_now_us_) {
      latch(CLOCK_FAULT);
      return false;
    }
    last_now_us_ = now_us;
    return true;
  }

  void latch(std::uint32_t bits) noexcept {
    if (!bits) return;
    latched_ |= bits;
    state_ = RuntimeState::FAULT_LATCHED;
    pending_ = 0;
  }

  void enter_prepare() noexcept {
    state_ = RuntimeState::PREPARE;
    pending_ = 0;
    inference_started_us_ = last_result_us_ = NO_TIMESTAMP;
  }

  RuntimeState state_ = RuntimeState::INIT;
  std::uint32_t latched_ = 0;
  Ticket serial_ = 0, pending_ = 0;
  Micros last_now_us_ = NO_TIMESTAMP, inference_started_us_ = NO_TIMESTAMP, last_result_us_ = NO_TIMESTAMP;
};

struct RuntimeTraceFrame {
  Micros time_us;
  double sample_us, map_us, pack_us, infer_us, total_us;
  RuntimeAges ages;
  std::size_t observed_cells;
  std::uint32_t fault_mask;
  RuntimeState state;
};

class TraceRingBuffer {
 public:
  static constexpr std::size_t CAPACITY = 1024;

  void push(const RuntimeTraceFrame& frame) noexcept {
    frames_[next_] = frame;
    next_ = (next_ + 1) % CAPACITY;
    size_ = std::min(size_ + 1, CAPACITY);
  }

  std::size_t size() const noexcept { return size_; }

  // I/O is explicitly outside the motor/control tick.
  void write_csv(std::ostream& out) const {
    out << "time_us,sample_us,map_us,pack_us,infer_us,total_us,imu_age_us,motor_age_us,command_age_us,"
           "lidar_age_us,inference_age_us,observed_cells,fault_mask,state\n";
    const std::size_t first = (next_ + CAPACITY - size_) % CAPACITY;
    for (std::size_t i = 0; i < size_; ++i) {
      const auto& f = frames_[(first + i) % CAPACITY];
      out << f.time_us << ',' << f.sample_us << ',' << f.map_us << ',' << f.pack_us << ',' << f.infer_us << ','
          << f.total_us << ',' << f.ages.imu_us << ',' << f.ages.motor_us << ',' << f.ages.command_us << ','
          << f.ages.lidar_us << ',' << f.ages.inference_us << ',' << f.observed_cells << ',' << f.fault_mask << ','
          << static_cast<unsigned>(f.state) << '\n';
    }
  }

 private:
  std::array<RuntimeTraceFrame, CAPACITY> frames_{};
  std::size_t next_ = 0, size_ = 0;
};

}  // namespace d1_gpu_lab
