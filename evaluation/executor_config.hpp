#pragma once

#include "ce/executor/executor.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ce::evaluation {

inline size_t requiredSizeEnvironment(const char* name) {
  const char* value = std::getenv(name);
  if (!value || value[0] == '\0')
    throw std::runtime_error(
        std::string("missing required environment variable ") + name);
  size_t parsed = 0;
  size_t consumed = 0;
  try {
    parsed = std::stoull(value, &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error(
        std::string(name) + " must be an unsigned byte count");
  }
  if (value[consumed] != '\0')
    throw std::runtime_error(
        std::string(name) + " must be an unsigned byte count");
  return parsed;
}

inline ExecutorConfig executorConfigFromEnvironment() {
  return {
      requiredSizeEnvironment("CE_EXECUTOR_FIFO_SLOT_BYTES"),
      requiredSizeEnvironment("CE_EXECUTOR_SCRATCH_BYTES")};
}

}  // namespace ce::evaluation
