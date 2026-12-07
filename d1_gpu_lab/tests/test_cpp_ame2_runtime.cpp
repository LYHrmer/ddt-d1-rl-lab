#include "../runtime_watchdog.hpp"

#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace d1_gpu_lab;
using Clock = std::chrono::steady_clock;

void check(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}

struct Frame {
  RawActorSensors raw;
  DepthRanges depth{};
  std::uint8_t reset_phase = 255;
  std::uint8_t has_depth = 0;

  const DepthRanges* ranges() const { return has_depth ? &depth : nullptr; }
};

std::vector<Frame> read_frames() {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  std::vector<Frame> frames;
  frames.reserve(75);
  Frame row;
  while (std::cin.read(reinterpret_cast<char*>(&row.reset_phase), 1)) {
    const auto read = [](auto& a) {
      std::cin.read(reinterpret_cast<char*>(a.data()), sizeof(float) * a.size());
    };
    std::cin.read(reinterpret_cast<char*>(&row.has_depth), 1);
    read(row.raw.gyro_body_rad_s);
    read(row.raw.imu_quat_wxyz);
    read(row.raw.command_vx_vy_wz);
    read(row.raw.joint_q_rad);
    read(row.raw.joint_dq_rad_s);
    read(row.raw.last_clipped_action);
    read(row.depth);
    check(static_cast<bool>(std::cin) && row.has_depth <= 1, "truncated or invalid input packet");
    frames.push_back(row);
  }
  check(std::cin.eof() && frames.size() == 75, "expected 3 x 25 raw frames");
  return frames;
}

class Actor {
 public:
  Actor(const char* path, const char* contract_hash)
      : session_(env_, path, options()),
        input_(Ort::Value::CreateTensor<float>(memory_, obs_.data(), obs_.size(), in_shape_.data(), in_shape_.size())),
        output_(Ort::Value::CreateTensor<float>(memory_, action_.data(), action_.size(), out_shape_.data(), out_shape_.size())) {
    check(std::string_view(OrtGetApiBase()->GetVersionString()) == "1.10.0", "runtime ORT must be 1.10.0");
    check(session_.GetInputCount() == 1 && session_.GetOutputCount() == 1, "expected one input and output");
    const auto in_type = session_.GetInputTypeInfo(0), out_type = session_.GetOutputTypeInfo(0);
    const auto in = in_type.GetTensorTypeAndShapeInfo(), out = out_type.GetTensorTypeAndShapeInfo();
    check(in.GetShape() == std::vector<int64_t>(in_shape_.begin(), in_shape_.end()) &&
          out.GetShape() == std::vector<int64_t>(out_shape_.begin(), out_shape_.end()) &&
          in.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
          out.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "actor ONNX has unexpected FP32 shapes");
    const auto meta = session_.GetModelMetadata();
    Ort::AllocatorWithDefaultOptions alloc;
    const auto equals = [&alloc](char* value, const char* expected) {
      const bool ok = value && std::string_view(value) == expected;
      if (value) alloc.Free(value);
      return ok;
    };
    check(equals(session_.GetInputName(0, alloc), in_names_[0]) &&
          equals(session_.GetOutputName(0, alloc), out_names_[0]) &&
          equals(meta.LookupCustomMetadataMap("d1.perception", alloc), "ame2_map") &&
          equals(meta.LookupCustomMetadataMap("d1.contract_sha256", alloc), contract_hash), "unexpected ONNX contract");
  }

  const ActorAction& run(const ActorObservation& observation) {
    obs_ = observation;
    session_.Run(run_options_, in_names_, &input_, 1, out_names_, &output_, 1);
    return action_;
  }

 private:
  static Ort::SessionOptions options() {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    opts.SetExecutionMode(ORT_SEQUENTIAL);
    return opts;
  }

  Ort::Env env_{ORT_LOGGING_LEVEL_ERROR, "d1-ame2-c1"};
  Ort::Session session_;
  Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::RunOptions run_options_{nullptr};
  const std::array<int64_t, 2> in_shape_{1, OBS_DIM}, out_shape_{1, ACTION_DIM};
  const char* in_names_[1]{"actor_obs"};
  const char* out_names_[1]{"nn_output"};
  ActorObservation obs_{};
  ActorAction action_{};
  Ort::Value input_, output_;
};

void compare(const std::vector<Frame>& rows, Actor& actor) {
  Ame2PolicyInput packer;
  for (const auto& row : rows) {
    if (row.reset_phase != 255) packer.reset(row.reset_phase);
    const auto obs = packer.step(row.raw, row.ranges());
    const auto& action = actor.run(obs);
    std::cout.write(reinterpret_cast<const char*>(obs.data()), sizeof(float) * obs.size());
    std::cout.write(reinterpret_cast<const char*>(action.data()), sizeof(float) * action.size());
  }
  check(static_cast<bool>(std::cout), "failed to write C++ parity outputs");
}

RuntimeSample fresh(Micros when) {
  return {when, when, when, when, when, {1.5F, 0.F, 0.F}, 0.F};
}

Micros micros(Clock::time_point time = Clock::now()) {
  return std::chrono::duration_cast<std::chrono::microseconds>(time.time_since_epoch()).count();
}

double elapsed(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::micro>(end - begin).count();
}

bool has_returns(const DepthRanges& scan) {
  for (float range : scan)
    if (range >= LocalElevationMap::RAY_MIN && range < LocalElevationMap::RAY_MAX) return true;
  return false;
}

void dump(const TraceRingBuffer& trace, const char* path) {
  std::ofstream stream(path);
  stream << std::setprecision(10);
  trace.write_csv(stream);
  stream.flush();
  check(static_cast<bool>(stream), "trace CSV write failed");
}

void benchmark(const std::vector<Frame>& rows, Actor& actor, const char* path) {
  Ame2PolicyInput packer;
  for (int i = 0; i < 48; ++i) {
    const auto& row = rows[i % rows.size()];
    if (row.reset_phase != 255) packer.reset(row.reset_phase);
    actor.run(packer.step(row.raw, row.ranges()));
  }
  RuntimeWatchdog watchdog;
  auto sample = fresh(micros());
  check(watchdog.prepare(sample), "benchmark failed to prepare");
  packer.reset();
  auto initial = packer.step(rows.front().raw, rows.front().ranges());
  const auto first_ticket = watchdog.begin_inference(sample, initial);
  const auto first = actor.run(initial);
  sample = fresh(micros());
  check(watchdog.finish_inference(sample.now_us, first_ticket, first) && watchdog.activate(sample), "benchmark failed to arm");
  const auto origin = Clock::now();
  Micros last_valid = sample.now_us;
  TraceRingBuffer trace;
  ActorAction requested{};
  requested[3] = 1.F;
  for (int tick = 0; tick < 1000; ++tick) {
    std::this_thread::sleep_until(origin + std::chrono::milliseconds(20 * tick));
    const auto start = Clock::now();
    const auto& row = rows[tick % rows.size()];
    auto raw = row.raw;
    if (row.reset_phase != 255) packer.reset(row.reset_phase);
    sample = fresh(micros(start));
    sample.command = raw.command_vx_vy_wz;
    const auto& q = raw.imu_quat_wxyz;
    sample.tilt_rad = std::acos(std::clamp(1.F - 2.F * (q[1]*q[1] + q[2]*q[2]), -1.F, 1.F));
    if (row.has_depth && has_returns(row.depth)) last_valid = sample.now_us;
    sample.last_valid_lidar_us = last_valid;
    raw.command_vx_vy_wz = watchdog.poll(sample).effective_command;
    const auto sampled = Clock::now();
    const auto body = packer.pack_body(raw);
    const auto body_done = Clock::now();
    const auto map = packer.update_map(raw, body, row.ranges());
    const auto map_done = Clock::now();
    const auto obs = Ame2PolicyInput::pack(body, map);
    const auto packed = Clock::now();
    sample.now_us = micros(packed);
    const auto ticket = watchdog.begin_inference(sample, obs);
    check(ticket != 0, "benchmark watchdog refused a finite observation");
    const auto infer_begin = Clock::now();
    const auto& action = actor.run(obs);
    const auto inferred = Clock::now();
    check(watchdog.finish_inference(micros(inferred), ticket, action), "benchmark inference watchdog latched");
    sample.now_us = micros(inferred);
    check(watchdog.gate_torque(sample, requested, raw.joint_dq_rad_s) == requested, "benchmark blocked torque");
    const auto decision = watchdog.poll(sample);
    const auto seen = std::count(map.begin() + 2 * MAP_CELLS, map.end(), 1.F);
    trace.push({micros(start) - micros(origin), elapsed(start, sampled), elapsed(body_done, map_done),
                elapsed(sampled, body_done) + elapsed(map_done, packed), elapsed(infer_begin, inferred),
                elapsed(start, Clock::now()), decision.ages, static_cast<std::size_t>(seen),
                decision.fault_mask, decision.state});
  }
  dump(trace, path);
}

RuntimeWatchdog armed(Micros now) {
  RuntimeWatchdog w;
  const auto sample = fresh(now);
  check(w.poll(sample).state == RuntimeState::IDLE && w.prepare(sample), "initial state transition failed");
  check(!w.activate(sample), "PREPARE allowed actuation before valid inference");
  const auto ticket = w.begin_inference(sample, {});
  check(ticket && w.finish_inference(now, ticket, {}) && w.activate(sample), "activation failed");
  return w;
}

void fault_tests(const char* path) {
  ActorAction torque{}, rates{};
  torque.fill(1.F);
  rates.fill(2.F);
  TraceRingBuffer trace;
  for (Micros i = 0; i < 1030; ++i) trace.push({i, 0., 0., 0., 0., 0., {}, 0, 0, RuntimeState::IDLE});
  const auto save = [&](const RuntimeSample& s, const RuntimeDecision& d) {
    trace.push({s.now_us, 0., 0., 0., 0., 0., d.ages, 0, d.fault_mask, d.state});
  };
  const std::array<Fault, 8> hard{IMU_TIMEOUT, MOTOR_TIMEOUT, INFERENCE_TIMEOUT, LIDAR_TIMEOUT,
                                 NONFINITE_OBSERVATION, NONFINITE_ACTION, EXCESS_TILT, INFERENCE_ERROR};
  Micros now = 1'000'000;
  for (Fault expected : hard) {
    auto w = armed(now);
    auto bad = fresh(now + 1);
    RuntimeWatchdog::Ticket lost_ticket = 0;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    switch (expected) {
      case IMU_TIMEOUT: bad.imu_us -= RuntimeWatchdog::IMU_LIMIT_US + 1; break;
      case MOTOR_TIMEOUT: bad.motor_us -= RuntimeWatchdog::MOTOR_LIMIT_US + 1; break;
      case INFERENCE_TIMEOUT:
        lost_ticket = w.begin_inference(fresh(now), {});
        bad = fresh(now + RuntimeWatchdog::INFERENCE_LIMIT_US);
        check(w.poll(bad).state == RuntimeState::RL_ACTIVE, "50 ms boundary must be inclusive");
        bad = fresh(bad.now_us + 1);
        break;
      case LIDAR_TIMEOUT: bad.last_valid_lidar_us -= RuntimeWatchdog::LIDAR_LIMIT_US + 1; break;
      case NONFINITE_OBSERVATION: {
        ActorObservation observation{};
        observation.back() = nan;
        check(!w.begin_inference(bad, observation), "accepted NaN observation");
        break;
      }
      case NONFINITE_ACTION: {
        ActorAction action{};
        action[3] = nan;
        const auto ticket = w.begin_inference(bad, {});
        check(ticket && !w.finish_inference(bad.now_us, ticket, action), "accepted NaN action");
        break;
      }
      case EXCESS_TILT: bad.tilt_rad = .901F; break;
      case INFERENCE_ERROR: w.report_inference_error(w.begin_inference(bad, {})); break;
      default: throw std::runtime_error("unhandled fault case");
    }
    const auto fault = w.poll(bad);
    check(fault.state == RuntimeState::FAULT_LATCHED && (fault.fault_mask & expected) &&
          fault.effective_command == Vector3{} && w.gate_torque(bad, torque, rates) == ActorAction{}, "hard fault did not cut torque");
    save(bad, fault);
    const auto recovered = fresh(bad.now_us + 1);
    check(w.poll(recovered).state == RuntimeState::FAULT_LATCHED &&
          w.gate_torque(recovered, torque, rates) == ActorAction{} && !w.prepare(recovered), "fault auto-recovered");
    auto unhealthy = recovered;
    unhealthy.imu_us = NO_TIMESTAMP;
    check(!w.clear_fault_and_rearm(unhealthy) && w.clear_fault_and_rearm(recovered), "explicit healthy rearm failed");
    check(w.poll(recovered).state == RuntimeState::PREPARE && w.gate_torque(recovered, torque, rates) == ActorAction{},
          "rearm skipped PREPARE");
    const auto new_ticket = w.begin_inference(recovered, {});
    check(!lost_ticket || !w.finish_inference(recovered.now_us, lost_ticket, {}), "obsolete completion admitted");
    check(new_ticket && w.finish_inference(recovered.now_us, new_ticket, {}) && w.activate(recovered), "failed fresh activation");
    now += 1'000'000;
  }

  auto w = armed(now);
  auto stale = fresh(now + 1);
  stale.command_us -= RuntimeWatchdog::COMMAND_LIMIT_US;
  check(w.poll(stale).effective_command == stale.command, "500 ms command boundary must be inclusive");
  --stale.command_us;
  const auto braking = w.poll(stale);
  const auto damping = w.gate_torque(stale, torque, rates);
  check(braking.state == RuntimeState::RL_ACTIVE && braking.fault_mask == COMMAND_TIMEOUT &&
        braking.effective_command == Vector3{} && damping[0] == -3.F && damping[3] == -1.F, "stale command did not brake");
  save(stale, braking);
  check(w.gate_torque(fresh(now + 2), torque, rates) == torque, "fresh command remained inhibited");
  auto time_fault = fresh(now + 1);
  check(w.poll(time_fault).fault_mask & CLOCK_FAULT, "backwards clock did not latch");
  time_fault.now_us = now + 3;
  save(time_fault, w.poll(time_fault));
  check(trace.size() == TraceRingBuffer::CAPACITY, "trace did not wrap at capacity");
  dump(trace, path);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "faults") {
      fault_tests(argv[2]);
    } else if (argc == 4 && std::string_view(argv[1]) == "compare") {
      Actor actor(argv[2], argv[3]);
      compare(read_frames(), actor);
    } else if (argc == 5 && std::string_view(argv[1]) == "benchmark") {
      Actor actor(argv[2], argv[3]);
      benchmark(read_frames(), actor, argv[4]);
    } else {
      return 2;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
