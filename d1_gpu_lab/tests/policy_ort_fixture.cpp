// Consume batch-one FP32 actor rows on stdin; emit the 16 deterministic outputs as FP32.
#include <onnxruntime_cxx_api.h>
#include <array>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "d1-deployment-probe");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  Ort::Session session(env, argv[1], options);
  if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) return 3;
  const auto input_info = session.GetInputTypeInfo(0);
  const auto output_info = session.GetOutputTypeInfo(0);
  const auto input_tensor = input_info.GetTensorTypeAndShapeInfo();
  const auto output_tensor = output_info.GetTensorTypeAndShapeInfo();
  auto shape = input_tensor.GetShape();
  if (shape.size() != 2 || shape[0] != 1 || (shape[1] != 627 && shape[1] != 635 && shape[1] != 942)) return 4;
  if (input_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_tensor.GetShape() != std::vector<int64_t>{1, 16}) return 5;
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<float> row(static_cast<std::size_t>(shape[1]));
  const char* in[] = {"actor_obs"};
  const char* out[] = {"nn_output"};
  while (std::cin.read(reinterpret_cast<char*>(row.data()), sizeof(float)*row.size())) {
    auto input = Ort::Value::CreateTensor<float>(memory, row.data(), row.size(), shape.data(), shape.size());
    auto values = session.Run(Ort::RunOptions{nullptr}, in, &input, 1, out, 1);
    if (values.front().GetTensorTypeAndShapeInfo().GetElementCount() != 16) return 5;
    std::cout.write(reinterpret_cast<const char*>(values.front().GetTensorData<float>()), sizeof(float)*16);
  }
  std::cerr << OrtGetApiBase()->GetVersionString() << '\n';
  return std::cin.eof() && std::cin.gcount() == 0 && std::cout ? 0 : 6;
}
