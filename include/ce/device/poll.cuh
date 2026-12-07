#pragma once

#if defined(__CUDACC__)

#include "ce/device/assert.cuh"

#include <cstdint>

#define CE_POLL_MAYBE_JAILBREAK(condition, max_spin_count)          \
  do {                                                              \
    [[maybe_unused]] int64_t ce_spin_count = 0;                      \
    while (condition) {                                              \
      CE_ASSERT_DEVICE((max_spin_count) < 0 ||                       \
                       ce_spin_count++ != (max_spin_count));          \
    }                                                               \
  } while (false)

#endif
