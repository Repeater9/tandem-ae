#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mscclpp_runtime.h"

namespace py = pybind11;

namespace {

class MscclppCommunicator {
 public:
  MscclppCommunicator(
      int rank, int worldSize, int device, py::function allgather)
      : rank_(rank),
        worldSize_(worldSize),
        device_(device),
        allgather_(std::move(allgather)) {
    TORCH_CHECK(rank >= 0 && rank < worldSize, "invalid MSCCL++ rank");
    TORCH_CHECK(worldSize >= 2 && worldSize <= 8, "MSCCL++ world size must be in [2, 8]");
    TORCH_CHECK(cudaSetDevice(device_) == cudaSuccess, "failed to select MSCCL++ CUDA device");

    size_t idBytes = mscclppUniqueIdBytes();
    std::string localId(idBytes, '\0');
    if (rank_ == 0) {
      checkRuntime(mscclppCreateUniqueId(localId.data(), localId.size(), error_, sizeof(error_)));
    }
    py::bytes payload(localId.data(), localId.size());
    std::string gathered = allgather_(payload).cast<std::string>();
    TORCH_CHECK(gathered.size() == idBytes * static_cast<size_t>(worldSize_),
                "MSCCL++ bootstrap returned the wrong unique ID size");

    runtime_ = mscclppRuntimeCreate(
        rank_, worldSize_, device_, gathered.data(), idBytes, error_, sizeof(error_));
    TORCH_CHECK(runtime_ != nullptr, "MSCCL++ communicator initialization failed: ", error_);
  }

  ~MscclppCommunicator() {
    if (runtime_ != nullptr) mscclppRuntimeDestroy(runtime_, false, nullptr, 0);
  }

  void registerBuffer(torch::Tensor buffer) {
    checkTensor(buffer, "buffer");
    int dtype = 0;
    if (buffer.scalar_type() == at::ScalarType::Half) {
      dtype = 1;
    } else if (buffer.scalar_type() == at::ScalarType::BFloat16) {
      dtype = 2;
    } else if (buffer.scalar_type() == at::ScalarType::Float) {
      dtype = 3;
    }
    checkRuntime(mscclppRuntimeRegisterBuffer(
        runtime_, buffer.data_ptr(), static_cast<size_t>(buffer.numel()), dtype,
        error_, sizeof(error_)));
    registeredTypes_[buffer.data_ptr()] = buffer.scalar_type();
  }

  void allReduce(torch::Tensor buffer) {
    checkTensor(buffer, "buffer");
    checkRegisteredType(buffer, "buffer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_).stream();
    checkRuntime(mscclppRuntimeAllreduce1(
        runtime_, buffer.data_ptr(), static_cast<size_t>(buffer.numel()),
        stream, error_, sizeof(error_)));
  }

  void synchronize() {
    TORCH_CHECK(runtime_ != nullptr, "MSCCL++ communicator is closed");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_).stream();
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess,
                "failed to synchronize MSCCL++ stream");
  }

  void close() {
    if (runtime_ == nullptr) return;
    checkRuntime(mscclppRuntimeDestroy(runtime_, true, error_, sizeof(error_)));
    runtime_ = nullptr;
  }

 private:
  void checkTensor(const torch::Tensor& tensor, const char* name) const {
    TORCH_CHECK(runtime_ != nullptr, "MSCCL++ communicator is closed");
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.get_device() == device_, name, " is on the wrong CUDA device");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        tensor.scalar_type() == at::ScalarType::Int ||
            tensor.scalar_type() == at::ScalarType::Half ||
            tensor.scalar_type() == at::ScalarType::BFloat16 ||
            tensor.scalar_type() == at::ScalarType::Float,
        name,
        " must have dtype torch.int32, torch.float16, torch.bfloat16, or torch.float32");
  }

  void checkRegisteredType(const torch::Tensor& tensor, const char* name) const {
    auto found = registeredTypes_.find(tensor.data_ptr());
    TORCH_CHECK(found != registeredTypes_.end(), "MSCCL++ buffer is not registered");
    TORCH_CHECK(tensor.scalar_type() == found->second,
                name, " dtype does not match the registered buffer");
  }

  void checkRuntime(int result) const {
    TORCH_CHECK(result == 0, "MSCCL++ runtime error: ", error_);
  }

  int rank_;
  int worldSize_;
  int device_;
  py::function allgather_;
  MscclppRuntime* runtime_ = nullptr;
  std::unordered_map<void*, at::ScalarType> registeredTypes_;
  mutable char error_[1024] = {};
};

}  // namespace

void registerMscclppBindings(py::module_& module) {
  py::class_<MscclppCommunicator>(module, "MscclppCommunicator")
      .def(py::init<int, int, int, py::function>())
      .def("register_buffer", &MscclppCommunicator::registerBuffer)
      .def("all_reduce", &MscclppCommunicator::allReduce)
      .def("synchronize", &MscclppCommunicator::synchronize)
      .def("close", &MscclppCommunicator::close);
}
