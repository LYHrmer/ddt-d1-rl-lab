#pragma once

#include "policy_input.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>

namespace d1_gpu_lab {

inline constexpr std::size_t MAP_NX = 15, MAP_NY = 7, MAP_CHANNELS = 3;
inline constexpr std::size_t MAP_CELLS = MAP_NX * MAP_NY;
inline constexpr std::size_t ACTION_DIM = 16;
inline constexpr std::size_t BODY_DIM = std::tuple_size<PolicyInput<false>::Input>::value;
inline constexpr std::size_t OBS_DIM = BODY_DIM + MAP_CHANNELS * MAP_CELLS;
inline constexpr std::string_view CONTRACT_VERSION = "d1_v3_ame2_rsl_ppo";
static_assert(OBS_DIM == 942 && BODY_DIM == 627 && ACTION_DIM == 16);
static_assert(MAP_NX == 15 && MAP_NY == 7 && MAP_CHANNELS == 3);
static_assert(CONTRACT_VERSION == "d1_v3_ame2_rsl_ppo");

using Vector3 = std::array<float, 3>;
using DepthRanges = std::array<float, 66>;
using MapFeatures = std::array<float, MAP_CHANNELS * MAP_CELLS>;
using ActorObservation = std::array<float, OBS_DIM>;
using ActorAction = std::array<float, ACTION_DIM>;

// Single-robot deployment port of LocalElevationMap with real measured ranges.
// Call at 50 Hz with a capture-time packet at 10 Hz. Transport latency belongs
// to this queue; do not apply a second two-tick delay upstream.
class LocalElevationMap {
 public:
  static constexpr float RAY_MIN = .12F, RAY_MAX = 2.50F;
  static constexpr std::uint32_t SAMPLE_TICKS = 5;
  static constexpr std::size_t DELAY_TICKS = 2;

  LocalElevationMap() { reset(); }

  void reset(std::uint32_t sample_phase = 0) noexcept {
    cells_.fill(Cell{});
    pending_ = {};
    phase_ = sample_phase % SAMPLE_TICKS;
  }

  bool sample_due() const noexcept { return phase_ == 0; }

  MapFeatures update(std::array<float, 4> wheel_dq, const Vector3& gyro, const Vector3& gravity,
                     const DepthRanges* ranges = nullptr) {
    require_finite(wheel_dq);
    require_finite(gyro);
    require_finite(gravity);
    std::sort(wheel_dq.begin(), wheel_dq.end());
    const float dx = ((wheel_dq[1] + wheel_dq[2]) * .5F) * (.087F * DT);
    const float gy = gravity[1], gz = gravity[2];
    const float dyaw = -(gy * gyro[1] + gz * gyro[2]) / std::max(gy * gy + gz * gz, .25F) * DT;
    if (!std::isfinite(dx) || !std::isfinite(dyaw)) throw std::invalid_argument("non-finite map odometry");
    const float c = std::cos(dyaw), s = std::sin(dyaw);
    warp(dx, dyaw, c, s);

    for (auto& packet : pending_) {
      for (std::size_t i = 0; i < packet.points.size(); ++i) {
        if (!packet.valid[i]) continue;
        auto& p = packet.points[i];
        const float x = p[0] - dx, y = p[1];
        p[0] = c * x + s * y;
        p[1] = -s * x + c * y;
      }
    }
    fuse(pending_.front());
    pending_[0] = pending_[1];
    pending_[1] = ranges && sample_due() ? back_project(*ranges, gravity) : Packet{};
    phase_ = (phase_ + 1) % SAMPLE_TICKS;
    return tensor();
  }

  MapFeatures tensor() const noexcept {
    MapFeatures out{};
    const float log_max = std::log(VAR_MAX / VAR_MIN);
    for (std::size_t i = 0; i < MAP_CELLS; ++i) {
      const Cell& v = cells_[i];
      const bool observed = v.support >= MIN_SUPPORT;
      out[i] = observed ? std::clamp(v.height / .30F, -1.F, 1.F) : 0.F;
      out[MAP_CELLS + i] = observed ? std::clamp(std::log(v.variance / VAR_MIN) / log_max, 0.F, 1.F) : 1.F;
      out[2 * MAP_CELLS + i] = observed ? 1.F : 0.F;
    }
    return out;
  }

 private:
  static constexpr float DT = .02F, RESOLUTION = .10F, NOMINAL_HEIGHT = .452374F;
  static constexpr float X_MIN = -.40F, Y_MIN = -.30F, MIN_SUPPORT = .05F;
  static constexpr float VAR_MIN = .01F * .01F, VAR_MEAS = .015F * .015F, VAR_MAX = .25F;

  struct Cell {
    float height = 0.F;
    float variance = VAR_MAX;
    float support = 0.F;
  };
  struct Packet {
    std::array<Vector3, 66> points{};
    std::array<bool, 66> valid{};
  };

  static constexpr std::size_t cell_index(int i, int j) noexcept {
    return static_cast<std::size_t>(i) * MAP_NY + static_cast<std::size_t>(j);
  }

  static constexpr bool inside(int i, int j) noexcept {
    return i >= 0 && i < static_cast<int>(MAP_NX) && j >= 0 && j < static_cast<int>(MAP_NY);
  }

  void warp(float dx, float dyaw, float c, float s) noexcept {
    const float growth = .02F * .02F * DT + .001F * (std::abs(dx) + std::abs(dyaw));
    std::array<Cell, MAP_CELLS> shifted{};
    for (int i = 0; i < static_cast<int>(MAP_NX); ++i) {
      for (int j = 0; j < static_cast<int>(MAP_NY); ++j) {
        const float x = static_cast<float>(i - 4) / 10.F, y = static_cast<float>(j - 3) / 10.F;
        const float nx = (c * x - s * y + dx - .30F) / .70F, ny = (s * x + c * y) / .30F;
        if (!(std::abs(nx) <= 1.F + 1e-6F && std::abs(ny) <= 1.F + 1e-6F)) continue;
        const float px = ((nx + 1.F) * .5F) * (MAP_NX - 1), py = ((ny + 1.F) * .5F) * (MAP_NY - 1);
        const int i0 = static_cast<int>(std::floor(px)), j0 = static_cast<int>(std::floor(py));
        float weight = 0.F, first = 0.F, second = 0.F;
        for (int di = 0; di <= 1; ++di) {
          for (int dj = 0; dj <= 1; ++dj) {
            if (!inside(i0 + di, j0 + dj)) continue;
            const Cell& v = cells_[cell_index(i0 + di, j0 + dj)];
            const float wx = di ? px - i0 : i0 + 1 - px, wy = dj ? py - j0 : j0 + 1 - py;
            const float w = wx * wy;
            weight += w * v.support;
            first += w * (v.support * v.height);
            second += w * (v.support * (v.variance + v.height * v.height));
          }
        }
        if (weight <= 1e-6F) continue;
        const float height = first / weight;
        const float variance = std::clamp(second / weight - height * height, VAR_MIN, VAR_MAX);
        shifted[cell_index(i, j)] = {height, std::min(variance + growth, VAR_MAX), weight};
      }
    }
    cells_ = shifted;
  }

  static float dot(const Vector3& a, const Vector3& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  static Vector3 normalise(const Vector3& v) noexcept {
    const float norm = std::max(std::sqrt(dot(v, v)), 1e-12F);
    return {v[0] / norm, v[1] / norm, v[2] / norm};
  }

  static const std::array<Vector3, 66>& ray_directions() {
    static const auto rays = [] {
      std::array<Vector3, 66> directions{};
      constexpr double rad = 3.14159265358979323846 / 180.;
      std::size_t i = 0;
      for (int pitch : {15, 24, 34, 45, 57, 70}) {
        for (int yaw = -40; yaw <= 40; yaw += 8) {
          const double p = pitch * rad, y = yaw * rad;
          directions[i++] = {static_cast<float>(std::cos(p) * std::cos(y)),
                             static_cast<float>(std::cos(p) * std::sin(y)), static_cast<float>(-std::sin(p))};
        }
      }
      return directions;
    }();
    return rays;
  }

  static Packet back_project(const DepthRanges& ranges, const Vector3& gravity) {
    const Vector3 up = normalise({-gravity[0], -gravity[1], -gravity[2]});
    const Vector3 forward = normalise({1.F - up[0] * up[0], -up[0] * up[1], -up[0] * up[2]});
    const Vector3 left{up[1] * forward[2] - up[2] * forward[1], up[2] * forward[0] - up[0] * forward[2],
                       up[0] * forward[1] - up[1] * forward[0]};
    Packet packet;
    const auto& directions = ray_directions();
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      const float r = ranges[i];
      if (!(r >= RAY_MIN && r < RAY_MAX)) continue;
      const Vector3 body{.36F + r * directions[i][0], r * directions[i][1], .055F + r * directions[i][2]};
      packet.points[i] = {dot(body, forward), dot(body, left), dot(body, up) + NOMINAL_HEIGHT};
      packet.valid[i] = true;
    }
    return packet;
  }

  // Torch round uses ties to even, including for coordinates outside the map.
  static int grid_round(float x) noexcept {
    const auto down = static_cast<int>(std::floor(x));
    const float part = x - down;
    return down + (part > .5F || (part == .5F && down % 2 != 0));
  }

  void fuse(const Packet& packet) noexcept {
    std::array<float, MAP_CELLS> high, second;
    high.fill(-std::numeric_limits<float>::infinity());
    second = high;
    std::array<std::uint8_t, MAP_CELLS> count{};
    for (std::size_t n = 0; n < packet.points.size(); ++n) {
      if (!packet.valid[n]) continue;
      const auto& p = packet.points[n];
      const float x = (p[0] - X_MIN) / RESOLUTION, y = (p[1] - Y_MIN) / RESOLUTION;
      if (!(x >= -.5F && x <= MAP_NX - .5F && y >= -.5F && y <= MAP_NY - .5F)) continue;
      const int i = grid_round(x), j = grid_round(y);
      if (!inside(i, j)) continue;
      const std::size_t cell = cell_index(i, j);
      ++count[cell];
      if (p[2] > high[cell]) {
        second[cell] = high[cell];
        high[cell] = p[2];
      } else {
        second[cell] = std::max(second[cell], p[2]);
      }
    }
    for (std::size_t i = 0; i < MAP_CELLS; ++i) {
      if (!count[i]) continue;
      const float measured = count[i] >= 3 ? second[i] : high[i];
      Cell& v = cells_[i];
      const float total = v.variance + VAR_MEAS;
      const float residual = measured - v.height;
      if (v.support < MIN_SUPPORT || std::abs(residual) > 3.F * std::sqrt(total)) {
        v = {measured, VAR_MEAS, 1.F};
      } else {
        const float gain = v.variance / total;
        v = {v.height + gain * residual, std::max(gain * VAR_MEAS, VAR_MIN), 1.F};
      }
    }
  }

  std::array<Cell, MAP_CELLS> cells_{};
  std::array<Packet, DELAY_TICKS> pending_{};
  std::uint32_t phase_ = 0;
};

class Ame2PolicyInput {
 public:
  using Body = PolicyInput<false>::Input;

  void reset(std::uint32_t sample_phase = 0) {
    proprioception_.reset();
    map_.reset(sample_phase);
  }

  bool sample_due() const noexcept { return map_.sample_due(); }

  Body pack_body(const RawActorSensors& raw) { return proprioception_.step(raw); }

  MapFeatures update_map(const RawActorSensors& raw, const Body& body, const DepthRanges* ranges = nullptr) {
    const auto& dq = raw.joint_dq_rad_s;
    return map_.update({dq[3], dq[7], dq[11], dq[15]}, raw.gyro_body_rad_s, {body[3], body[4], body[5]}, ranges);
  }

  static ActorObservation pack(const Body& body, const MapFeatures& map) noexcept {
    ActorObservation obs;
    std::copy(map.begin(), map.end(), std::copy(body.begin(), body.end(), obs.begin()));
    return obs;
  }

  ActorObservation step(const RawActorSensors& raw, const DepthRanges* ranges = nullptr) {
    const auto body = pack_body(raw);
    return pack(body, update_map(raw, body, ranges));
  }

 private:
  PolicyInput<false> proprioception_;
  LocalElevationMap map_;
};

}  // namespace d1_gpu_lab
