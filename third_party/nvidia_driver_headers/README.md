# NVIDIA driver headers

These headers support the driver clock queries in
[`driver_clock.hpp`](../../profiler/src/driver_clock.hpp).
They are bundled so the cost profilers build without a separate NVIDIA driver
source checkout.

Source: NVIDIA's [open-gpu-kernel-modules, release 570.133.20](https://github.com/NVIDIA/open-gpu-kernel-modules/tree/570.133.20),
commit `e8113f665d936d9f30a6d508f3bacd1e148539be`.

The 26 headers are copied without modification from these upstream include
roots, preserving paths relative to each root under `include/`:

- `src/common/sdk/nvidia/inc/`
- `src/nvidia/arch/nvalloc/unix/include/`

The set includes the driver headers directly included by `driver_clock.hpp`
and all their transitive NVIDIA header dependencies. Each file retains its
original NVIDIA copyright notice and MIT license text.

These files provide declarations only. Runtime driver clock queries still
require an installed NVIDIA driver supporting the timer control commands.
