// Read raw IMU/remote/encoder/action/range packets; emit exactly the batch-one ORT input.
#include "../policy_input.hpp"
#include <cstdint>
#include <iostream>
#include <string>

template<std::size_t N>
bool read_array(std::array<float, N>& values) {
  return static_cast<bool>(std::cin.read(reinterpret_cast<char*>(values.data()), sizeof(float)*N));
}

template<bool Perceptive>
int verify_stream() {
  d1_gpu_lab::PolicyInput<Perceptive> buffer;
  std::uint8_t reset;
  while (std::cin.read(reinterpret_cast<char*>(&reset), sizeof(reset))) {
    d1_gpu_lab::RawActorSensors s;
    if (!read_array(s.gyro_body_rad_s) || !read_array(s.imu_quat_wxyz) || !read_array(s.command_vx_vy_wz)
        || !read_array(s.joint_q_rad) || !read_array(s.joint_dq_rad_s) || !read_array(s.last_clipped_action)
        || !read_array(s.wheelpath_ranges_m)) return 2;
    if (reset) buffer.reset();
    const auto packed = buffer.step(s);
    std::cout.write(reinterpret_cast<const char*>(packed.data()), sizeof(float)*packed.size());
  }
  return std::cin.eof() && std::cout ? 0 : 2;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string mode = argv[1];
  if (mode == "perceptive") return verify_stream<true>();
  if (mode == "blind") return verify_stream<false>();
  return 2;
}
