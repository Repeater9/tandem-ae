#include <torch/extension.h>

#include <pybind11/pybind11.h>

namespace py = pybind11;

void registerMscclppBindings(py::module_& module);
void registerCeBindings(py::module_& module);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  registerCeBindings(module);
  registerMscclppBindings(module);
}
