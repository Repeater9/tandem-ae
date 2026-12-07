#include "workload.cuh"
namespace {
struct Statistics {
  double minimumUs = 0.0;
  double averageUs = 0.0;
  double medianUs = 0.0;
};

struct TypeSpec {
  std::string name;
  ce::DataType dataType;
  size_t bytes;
};

struct BenchmarkConfig {
  int threads;
  int blocks = 0;
  int sources = 0;
  size_t reductionBytes = 0;
  int warmups = 0;
  int iterations = 0;
  TypeSpec type;
  int repetitions = 0;

};

Statistics statistics(std::vector<float> milliseconds) {
  if (milliseconds.empty())
    throw std::runtime_error("empty timing sample");
  std::sort(milliseconds.begin(), milliseconds.end());
  const double sum = std::accumulate(
      milliseconds.begin(), milliseconds.end(), 0.0);
  const size_t middle = milliseconds.size() / 2;
  const double median =
      milliseconds.size() % 2 != 0
          ? milliseconds[middle]
          : (milliseconds[middle - 1] + milliseconds[middle]) /
                2.0;
  return {
      static_cast<double>(milliseconds.front()) * 1000.0,
      sum / milliseconds.size() * 1000.0,
      median * 1000.0,
  };
}

TypeSpec parseType(const std::string& name) {
  if (name == "int32")
    return {name, ce::DataType::Int32, sizeof(int32_t)};
  if (name == "float32")
    return {name, ce::DataType::Float32, sizeof(float)};
  if (name == "float16")
    return {name, ce::DataType::Float16, sizeof(half)};
  if (name == "bfloat16")
    return {name, ce::DataType::BFloat16,
            sizeof(__nv_bfloat16)};
  throw std::runtime_error("unsupported datatype: " + name);
}

BenchmarkConfig parseConfig(
    const std::vector<std::string>& fields) {
  const size_t expectedFields = 8;
  if (fields.size() != expectedFields)
    throw std::runtime_error(
        "a benchmark coordinate must contain " +
        std::to_string(expectedFields) + " fields");
  BenchmarkConfig config;
  config.threads = std::stoi(fields[0]);
  config.blocks = std::stoi(fields[1]);
  config.sources = std::stoi(fields[2]);
  config.reductionBytes = std::stoull(fields[3]);
  config.warmups = std::stoi(fields[4]);
  config.iterations = std::stoi(fields[5]);
  config.type = parseType(fields[6]);
  config.repetitions = std::stoi(fields[7]);
  if (config.blocks <= 0 || config.sources < 2 ||
      config.sources > 8 || config.reductionBytes == 0 ||
      config.reductionBytes % 16 != 0 || config.warmups < 0 ||
      config.iterations <= 0 || config.repetitions <= 0)
    throw std::runtime_error("invalid benchmark arguments");
  return config;
}

std::vector<BenchmarkConfig> loadManifest(
    const std::string& path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot open manifest: " + path);

  std::vector<BenchmarkConfig> configs;
  std::string line;
  bool first = true;
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    if (first && line.rfind("threads\t", 0) == 0) {
      first = false;
      continue;
    }
    first = false;
    configs.push_back(parseConfig(splitTabs(line)));
  }
  if (configs.empty())
    throw std::runtime_error("benchmark manifest is empty");
  return configs;
}

void printHeader() {
  std::cout
      << "blocks,sources,threads,datatype,reduction_bytes,warmups,"
         "iterations,repetitions,t2_min_us,t2_avg_us,t2_median_us,"
         "t4_min_us,t4_avg_us,t4_median_us,reduction_us,"
         "output_GBps,memory_GBps\n";
}

void runCoordinate(const BenchmarkConfig& config) {
  const size_t reductionElements =
      config.reductionBytes / config.type.bytes;
  const size_t inputBytes =
      MaxSteps * static_cast<size_t>(config.sources) *
      config.reductionBytes;
  const size_t outputBytes = MaxSteps * config.reductionBytes;

  DeviceAllocation input(inputBytes);
  DeviceAllocation output(outputBytes);
  DeviceAllocation errors(sizeof(unsigned long long));

  cudaStream_t stream = nullptr;
  CE_CUDA_CHECK(cudaStreamCreateWithFlags(
      &stream, cudaStreamNonBlocking));

  ce::LocalReduction t2(2, config.sources, config.reductionBytes, config.blocks, config.threads,
                        config.type.dataType, input.get(), output.get());
  ce::LocalReduction t4(4, config.sources, config.reductionBytes, config.blocks, config.threads,
                        config.type.dataType, input.get(), output.get());
  switch (config.type.dataType) {
    case ce::DataType::Float16:
      initializeAndValidate<half>(
          input.get(), output.get(), errors.get(),
          reductionElements, config.sources, stream, t4);
      break;
    case ce::DataType::BFloat16:
      initializeAndValidate<__nv_bfloat16>(
          input.get(), output.get(), errors.get(),
          reductionElements, config.sources, stream, t4);
      break;
    case ce::DataType::Float32:
      initializeAndValidate<float>(
          input.get(), output.get(), errors.get(),
          reductionElements, config.sources, stream, t4);
      break;
    case ce::DataType::Int32:
      initializeAndValidate<int32_t>(
          input.get(), output.get(), errors.get(),
          reductionElements, config.sources, stream, t4);
      break;
  }
  unsigned long long hostErrors = 0;
  CE_CUDA_CHECK(cudaMemcpyAsync(
      &hostErrors, errors.get(), sizeof(hostErrors),
      cudaMemcpyDeviceToHost, stream));
  CE_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (hostErrors != 0)
    throw std::runtime_error(
        "T4 reduction correctness failed with " +
        std::to_string(hostErrors) + " mismatches");


  for (int i = 0; i < config.warmups; ++i) {
    t2.execute(stream);
    t4.execute(stream);
  }
  CE_CUDA_CHECK(cudaStreamSynchronize(stream));
  const size_t repetitions = config.repetitions;
  const size_t samples = 2 * size_t(config.iterations) * repetitions;
  ActivityCollector collector;
  collector.startInMemory(0, samples, ActivityCollector::Kind::Kernels);
  for (int i = 0; i < config.iterations; ++i) {
    for (auto* work : {i % 2 ? &t4 : &t2, i % 2 ? &t2 : &t4})
      for (size_t j = 0; j < repetitions; ++j) work->execute(stream);
  }
  CE_CUDA_CHECK(cudaStreamSynchronize(stream));
  collector.finish();
  const auto records = collector.kernelActivities();
  if (records.size() != samples) throw std::runtime_error("unexpected executor kernel count");
  std::vector<float> pairs, twos, fours;
  size_t next = 0;
  for (int i = 0; i < config.iterations; ++i) {
    float durations[2] = {};
    for (int phase = 0; phase < 2; ++phase) {
      uint64_t ns = 0;
      for (size_t j = 0; j < repetitions; ++j) {
        const auto& record = records[next++];
        if (record.endNs <= record.startNs || record.streamId != records.front().streamId)
          throw std::runtime_error("invalid executor kernel activity");
        ns += record.endNs - record.startNs;
      }
      durations[(phase + i) % 2] = double(ns) / repetitions / 1e6;
    }
    twos.push_back(durations[0]);
    fours.push_back(durations[1]);
    pairs.push_back((durations[1] - durations[0]) / 2);
  }
  const auto t2Stats = statistics(twos), t4Stats = statistics(fours);
  const double reductionUs = statistics(pairs).medianUs;
  if (reductionUs <= 0) throw std::runtime_error("non-positive paired reduction duration");
  const double outputGbps =
      static_cast<double>(config.reductionBytes) /
      (reductionUs * 1000.0);
  const double memoryGbps =
      static_cast<double>(config.sources + 1) * outputGbps;

  std::cout
      << config.blocks << "," << config.sources << ","
      << config.threads << "," << config.type.name << ","
      << config.reductionBytes << "," << config.warmups << ","
      << config.iterations << "," << repetitions << ","
      << std::fixed << std::setprecision(6)
      << t2Stats.minimumUs << "," << t2Stats.averageUs << ","
      << t2Stats.medianUs << "," << t4Stats.minimumUs << ","
      << t4Stats.averageUs << "," << t4Stats.medianUs << ","
      << reductionUs << "," << outputGbps << ","
      << memoryGbps << std::endl;

  CE_CUDA_CHECK(cudaStreamDestroy(stream));
}
}

int runReduction(int argc, char** argv) {
  if (argc != 3 || std::string(argv[1]) != "--manifest")
    throw std::runtime_error("reduction requires --manifest PATH");
  printHeader();
  for (const auto& config : loadManifest(argv[2])) runCoordinate(config);
  return 0;
}
