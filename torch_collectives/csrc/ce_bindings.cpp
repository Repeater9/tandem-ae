#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <pybind11/pybind11.h>

#include "ce/core/communicator.hpp"
#include "ce/executor/execution_plan.hpp"
#include "ce/executor/executor.hpp"

#include <cuda_runtime_api.h>

#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

namespace py = pybind11;

namespace {

class ProcessGroupBootstrap final : public ce::Bootstrap {
 public:
  ProcessGroupBootstrap(
      int rank, int size, py::function allGather,
      py::function barrier)
      : rank_(rank),
        size_(size),
        allGather_(std::move(allGather)),
        barrier_(std::move(barrier)) {
    TORCH_CHECK(rank_ >= 0 && rank_ < size_, "invalid CE rank");
    TORCH_CHECK(size_ >= 2, "CE world size must be at least two");
  }

  int rank() const override { return rank_; }
  int size() const override { return size_; }

  void allGather(
      const void* local, size_t bytes, void* gathered) override {
    py::gil_scoped_acquire gil;
    py::bytes payload(
        static_cast<const char*>(local), bytes);
    std::string result =
        allGather_(std::move(payload)).cast<std::string>();
    TORCH_CHECK(
        result.size() == bytes * static_cast<size_t>(size_),
        "CE bootstrap all-gather returned ", result.size(),
        " bytes, expected ",
        bytes * static_cast<size_t>(size_));
    std::memcpy(gathered, result.data(), result.size());
  }

  void barrier() override {
    py::gil_scoped_acquire gil;
    barrier_();
  }

 private:
  int rank_;
  int size_;
  py::function allGather_;
  py::function barrier_;
};

ce::DataType dataType(const torch::Tensor& tensor) {
  switch (tensor.scalar_type()) {
    case at::ScalarType::Half:
      return ce::DataType::Float16;
    case at::ScalarType::BFloat16:
      return ce::DataType::BFloat16;
    case at::ScalarType::Float:
      return ce::DataType::Float32;
    case at::ScalarType::Int:
      return ce::DataType::Int32;
    default:
      TORCH_CHECK(
          false,
          "CE supports torch.float16, torch.bfloat16, "
          "torch.float32, and torch.int32");
  }
}

void checkTensor(
    const torch::Tensor& tensor, int device,
    const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(
      tensor.get_device() == device, name,
      " is on the wrong CUDA device");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  (void)dataType(tensor);
}

struct Prepared {
  std::unique_ptr<ce::PreparedExecution> execution;
};

class CeCommunicator {
 public:
  CeCommunicator(
      int rank, int worldSize, int device,
      size_t fifoSlotBytes, size_t scratchBytes,
      py::function allGather, py::function barrier)
      : device_(device),
        bootstrap_(std::make_shared<ProcessGroupBootstrap>(
            rank, worldSize, std::move(allGather),
            std::move(barrier))) {
    TORCH_CHECK(
        cudaSetDevice(device_) == cudaSuccess,
        "failed to select CE CUDA device");
    executor_ = std::make_unique<ce::Executor>(
        bootstrap_,
        ce::ExecutorConfig{fifoSlotBytes, scratchBytes},
        device_);
  }

  ~CeCommunicator() { closeNoThrow(); }

  void preparePlan(
      torch::Tensor output, torch::Tensor input,
      const std::string& planPath) {
    (void)getPrepared(output, input, planPath);
  }

  void executePlan(
      torch::Tensor output, torch::Tensor input,
      const std::string& planPath) {
    Prepared& prepared = getPrepared(output, input, planPath);
    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(device_).stream();
    prepared.execution->execute(stream);
  }

  void synchronize() {
    TORCH_CHECK(!closed_, "CE communicator is closed");
    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(device_).stream();
    TORCH_CHECK(
        cudaStreamSynchronize(stream) == cudaSuccess,
        "failed to synchronize CE stream");
  }

  void close() {
    if (closed_) return;
    TORCH_CHECK(
        cudaSetDevice(device_) == cudaSuccess,
        "failed to select CE CUDA device");
    TORCH_CHECK(
        cudaDeviceSynchronize() == cudaSuccess,
        "failed to drain CE completion callbacks");
    prepared_.clear();
    executor_.reset();
    closed_ = true;
  }

 private:
  Prepared& getPrepared(
      torch::Tensor output, torch::Tensor input,
      const std::string& planPath) {
    checkTensor(input, device_, "input");
    checkTensor(output, device_, "output");
    TORCH_CHECK(
        input.scalar_type() == output.scalar_type(),
        "CE input/output dtypes must match");
    TORCH_CHECK(!closed_, "CE communicator is closed");

    const std::string key =
        planPath + ":" +
        std::to_string(
            reinterpret_cast<uintptr_t>(input.data_ptr())) +
        ":" +
        std::to_string(
            reinterpret_cast<uintptr_t>(output.data_ptr())) +
        ":" + std::to_string(input.nbytes()) +
        ":" + std::to_string(output.nbytes()) +
        ":" + std::to_string(
            static_cast<int>(input.scalar_type()));
    auto found = prepared_.find(key);
    if (found == prepared_.end()) {
      ce::ExecutionPlan plan(planPath);
      TORCH_CHECK(
          plan.rankCount() == bootstrap_->size(),
          "CE plan rank count does not match ProcessGroup");
      TORCH_CHECK(
          plan.matches(input.nbytes(), bootstrap_->size()),
          "CE plan does not match input bytes/world size");
      auto prepared = std::make_unique<Prepared>();
      prepared->execution = executor_->prepare(
          plan, input.data_ptr(), input.nbytes(),
          output.data_ptr(), output.nbytes(), dataType(input));
      found =
          prepared_.emplace(key, std::move(prepared)).first;
    }
    return *found->second;
  }

  void closeNoThrow() noexcept {
    try {
      close();
    } catch (...) {
    }
  }

  int device_;
  std::shared_ptr<ProcessGroupBootstrap> bootstrap_;
  std::unique_ptr<ce::Executor> executor_;
  std::unordered_map<std::string, std::unique_ptr<Prepared>>
      prepared_;
  bool closed_ = false;
};

}  // namespace

void registerCeBindings(py::module_& module) {
  py::class_<CeCommunicator>(module, "CeCommunicator")
      .def(py::init<
           int, int, int, size_t, size_t,
           py::function, py::function>())
      .def("prepare_plan", &CeCommunicator::preparePlan)
      .def("execute_plan", &CeCommunicator::executePlan)
      .def("synchronize", &CeCommunicator::synchronize)
      .def("close", &CeCommunicator::close);
}
