#pragma once

#if defined(__CUDACC__)

#include <cstdint>

#if !defined(DEBUG_BUILD)

#define CE_ASSERT_DEVICE(condition) ((void)0)

#else

extern "C" __host__ __device__ void __assert_fail(
    const char* assertion, const char* file,
    unsigned int line, const char* function) noexcept;

#define CE_ASSERT_DEVICE(condition)                            \
  do {                                                         \
    if (!(condition)) {                                        \
      __assert_fail(#condition, __FILE__, __LINE__,             \
                    __PRETTY_FUNCTION__);                       \
    }                                                          \
  } while (false)

#endif

#endif
